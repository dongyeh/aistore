// Package ais provides AIStore's proxy and target nodes.
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: MIT
 */
package ais

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/NVIDIA/aistore/api/apc"
	"github.com/NVIDIA/aistore/cmn"
	"github.com/NVIDIA/aistore/cmn/cos"
	"github.com/NVIDIA/aistore/cmn/feat"
	"github.com/NVIDIA/aistore/cmn/mono"
	"github.com/NVIDIA/aistore/core"
	"github.com/NVIDIA/aistore/reb"
	"github.com/NVIDIA/aistore/stats"
)

const (
	firstRangeWindow       = 30 * time.Second
	firstRangeMax          = 4 * cos.MiB
	firstRangeMinObject    = 16 * cos.MiB
	firstRangeBufferBudget = 64 * cos.MiB
	firstRangeKeyBudget    = 16 * cos.MiB
	firstRangeEntries      = 65536
)

type firstSuffixGETKey struct{}

type (
	firstRangeKey struct {
		bid  uint64
		name string
	}
	firstRangeEntry struct {
		refs    int
		expires int64
	}
	firstRangeState struct {
		mu       sync.Mutex
		entries  map[firstRangeKey]*firstRangeEntry
		keyBytes int
		buffers  int64
	}
)

// A tracked ordinary fill holds its reference through completion, even if its client is slow.
func (s *firstRangeState) begin(k firstRangeKey, length, now int64) (tracked, first bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if e := s.entries[k]; e != nil {
		if e.refs != 0 || now < e.expires {
			e.refs++
			return true, false
		}
		delete(s.entries, k)
		s.keyBytes -= len(k.name)
	}
	if length <= 0 || s.buffers+length > firstRangeBufferBudget ||
		len(s.entries) >= firstRangeEntries || s.keyBytes+len(k.name) > firstRangeKeyBudget {
		return false, false
	}
	if s.entries == nil {
		s.entries = make(map[firstRangeKey]*firstRangeEntry)
	}
	k.name = strings.Clone(k.name)
	s.entries[k] = &firstRangeEntry{refs: 1}
	s.keyBytes += len(k.name)
	s.buffers += length
	return true, true
}

func (s *firstRangeState) finish(k firstRangeKey, now int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	e := s.entries[k]
	e.refs--
	if e.refs == 0 {
		e.expires = now + int64(firstRangeWindow)
	}
}

func (s *firstRangeState) release(length int64) {
	s.mu.Lock()
	s.buffers -= length
	s.mu.Unlock()
}

func (s *firstRangeState) housekeep(now int64) time.Duration {
	s.mu.Lock()
	defer s.mu.Unlock()
	for k, e := range s.entries {
		if e.refs == 0 && now >= e.expires {
			delete(s.entries, k)
			s.keyBytes -= len(k.name)
		}
	}
	return firstRangeWindow
}

// A negative offset denotes a suffix, resolved only after admission.
func parseFirstRange(h string) (length, offset int64) {
	span, ok := strings.CutPrefix(h, "bytes=")
	left, right, dash := strings.Cut(span, "-")
	if !ok || !dash {
		return 0, 0
	}
	if left == "" {
		n, err := strconv.ParseUint(right, 10, 63)
		if err != nil || n == 0 || n > firstRangeMax {
			return 0, 0
		}
		return int64(n), -int64(n)
	}
	start, e1 := strconv.ParseUint(left, 10, 63)
	end, e2 := strconv.ParseUint(right, 10, 63)
	if e1 != nil || e2 != nil || end < start || end-start >= firstRangeMax {
		return 0, 0
	}
	return int64(end - start + 1), int64(start)
}

func (goi *getOI) firstRangeCandidate(bp core.Backend) (length, offset int64) {
	switch bp.Provider() {
	case apc.AWS, apc.GCP, apc.Azure, apc.OCI, apc.AIS:
	default:
		return 0, 0
	}
	hdr := goi.req.Header
	ranges := hdr.Values(cos.HdrRange)
	if len(ranges) != 1 || goi.ranges.Size != 0 || goi.dpq.isArch() || goi.dpq.isGFN ||
		goi.lom.ValidateColdGet() || goi.lom.IsFeatureSet(feat.S3PresignedRequest) ||
		hdr.Get(apc.HdrBlobDownload) != "" || hdr.Get(apc.HdrBlobThreshold) != "" {
		return 0, 0
	}
	length, offset = parseFirstRange(ranges[0])
	if length == 0 {
		return 0, 0
	}
	for _, k := range []string{"If-Match", "If-None-Match", "If-Range", "If-Modified-Since", "If-Unmodified-Since"} {
		if _, ok := hdr[k]; ok {
			return 0, 0
		}
	}
	q := goi.req.URL.Query()
	if q.Has("versionId") ||
		core.RR.BackingOff(goi.lom.Bprops()) || reb.IsGFN() || goi.t.res.IsActive(0) || coldRangeBusy() {
		return 0, 0
	}
	return length, offset
}

// Reserve the reader before registering a new key: a saturated target starts no attempt.
func (goi *getOI) admitFirstRange(bp core.Backend, k firstRangeKey) (length, offset int64, tracked, first bool) {
	length, offset = goi.firstRangeCandidate(bp)
	reserved := length > 0 && core.RR.Reserve(1, core.RR.Limit()) != 0
	if !reserved {
		length = 0
	}
	tracked, first = goi.t.firstRanges.begin(k, length, mono.NanoTime())
	if reserved && !first {
		core.RR.Release(1)
	}
	return
}

func isFirstRangeThrottle(ctx context.Context, code int, err error) bool {
	return (code == http.StatusTooManyRequests || code == http.StatusServiceUnavailable || (err != nil && cmn.IsErrTooManyRequests(err))) && core.IsFirstColdRange(ctx)
}

// A suffix depends on two backend responses. Select an identity enforced by
// that provider's range reader (remote AIS checks the native GET revision).
func firstSuffixPin(provider string, oa *cmn.ObjAttrs) *core.ObjPin {
	p := core.NewObjPin(provider, oa)
	if p == nil {
		return nil
	}
	switch provider {
	case apc.AIS:
		if oa.Version() != "" {
			return p
		}
	case apc.GCP:
		if gen, err := strconv.ParseInt(p.Version, 10, 64); err == nil && gen > 0 {
			p.ETag = ""
			return p
		}
	case apc.AWS, apc.Azure, apc.OCI:
		if p.ETag != "" && !strings.HasPrefix(p.ETag, "W/") && strings.IndexFunc(p.ETag, func(r rune) bool { return r < 0x21 || r == '"' || r == 0x7f }) < 0 {
			p.Version = ""
			return p
		}
	}
	return nil
}

// Wait for a concurrent fill without keeping a canceled suffix request alive.
func (goi *getOI) relockAfterSuffix(ctx context.Context) error {
	for delay := time.Millisecond; !goi.lom.TryLock(false); delay = min(2*delay, cos.PollSleepShort) {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(delay):
		}
	}
	return nil
}

// Bound the metadata request separately; the range reader manages its own body deadline.
func (goi *getOI) firstSuffixHead(ctx context.Context, bp core.Backend) (*cmn.ObjAttrs, int, error) {
	tout := cmn.Rom.SendFile()
	if tout <= 0 || cmn.Rom.Features().IsSet(feat.DisableGetDeadline) {
		return bp.HeadObj(ctx, goi.lom, nil)
	}
	headCtx, cancel := context.WithTimeout(ctx, tout)
	defer cancel()
	oa, code, err := bp.HeadObj(headCtx, goi.lom, nil)
	if headCtx.Err() == context.DeadlineExceeded && ctx.Err() == nil {
		if bp.Provider() != apc.AIS { // remote AIS does not register the cloud GET timeout counter
			vlabs := map[string]string{stats.VlabBucket: goi.lom.Bck().Cname("")}
			goi.t.statsT.IncWith(bp.MetricName(stats.GetTimeoutCount), vlabs)
		}
		return nil, http.StatusGatewayTimeout, cmn.NewErrRemoteGetTimeout(tout, cmn.XferRenewSize(tout))
	}
	return oa, code, err
}

func (goi *getOI) firstSuffixReader(ctx context.Context, bp core.Backend, length int64) (core.GetReaderResult, int64) {
	oa, code, err := goi.firstSuffixHead(ctx, bp)
	if err != nil {
		switch bp.Provider() {
		case apc.AWS, apc.AIS, apc.OCI:
			// Ordinary GET does not require this HEAD. Let GET resolve access and presence.
			switch code {
			case http.StatusUnauthorized, http.StatusForbidden, http.StatusNotFound, http.StatusMethodNotAllowed, http.StatusNotImplemented:
				return core.GetReaderResult{}, 0
			}
		}
		return core.GetReaderResult{Err: err, ErrCode: code}, 0
	}
	if ctx.Err() != nil || oa == nil || oa.Size < firstRangeMinObject {
		return core.GetReaderResult{}, 0
	}
	pin := firstSuffixPin(bp.Provider(), oa)
	if pin == nil {
		return core.GetReaderResult{}, 0
	}
	offset := oa.Size - length // admitted length <= 4 MiB, object >= 16 MiB
	ctx = context.WithValue(ctx, firstSuffixGETKey{}, true)
	res := bp.GetObjReader(ctx, goi.lom, offset, length, pin)
	if res.ErrCode == http.StatusRequestedRangeNotSatisfiable {
		// The absolute range from HEAD no longer fits. Re-evaluate the original suffix.
		res.Err, res.ErrCode = errors.ErrUnsupported, 0
	} else if info := res.Range; res.Err == nil && info != nil && info.Err == nil {
		actual := firstSuffixPin(bp.Provider(), &info.Attrs)
		switch {
		case actual == nil || *actual != *pin:
			info.Err = cos.NewErrPreconditionFailed(errors.New("suffix object revision changed"))
		case oa.Size != info.Attrs.Size && bp.Provider() == apc.AIS:
			// Deleting and recreating a remote AIS object can restart its version counter.
			info.Err = cos.NewErrPreconditionFailed(errors.New("remote AIS suffix size changed"))
		case oa.Size != info.Attrs.Size:
			info.Err = fmt.Errorf("suffix object size changed from %d to %d with unchanged revision", oa.Size, info.Attrs.Size)
		}
	}
	return res, offset
}

// A suffix drops its read lock before contacting the backend; an explicit read keeps its write lock through a fallback.
func (goi *getOI) tryFirstRange(bp core.Backend, offset, length int64) (done bool, code int, err error) {
	s := &goi.t.firstRanges
	defer s.release(length)
	wholeType := cos.ChecksumNone
	if !goi.dpq.isS3 && !goi.lom.CksumConf().EnableReadRange {
		wholeType = goi.lom.CksumType()
	}
	res, offset, data, code, err := goi.readFirstRange(bp, offset, length, wholeType)
	switch {
	case goi.req.Context().Err() != nil:
		code, err = http.StatusRequestTimeout, goi.req.Context().Err()
	case code == http.StatusRequestedRangeNotSatisfiable:
		if re, ok := errors.AsType[*cos.ErrRangeNotSatisfiable](err); ok {
			if size := re.Size(); size >= 0 && offset >= size {
				goi.w.Header().Set(cos.HdrContentRange, fmt.Sprintf("bytes */%d", size))
			}
		}
	case errors.Is(err, errors.ErrUnsupported):
		return false, 0, nil // regular fill handles the original Range against the local object
	case err != nil && cos.IsErrPreconditionFailed(err):
		return false, 0, nil
	case err == nil && data == nil:
		return false, 0, nil
	}
	goi.remoteOnly = true
	if !goi.unlocked {
		goi.lom.Unlock(true)
		goi.unlocked = true
	}
	if err != nil {
		return true, code, err
	}
	return true, 0, goi.sendFirstRange(&res.Range.Attrs, data, offset, wholeType)
}

func (goi *getOI) readFirstRange(bp core.Backend, offset, length int64, wholeType string) (res core.GetReaderResult, start int64, data []byte, code int, err error) {
	ctx, cancel := context.WithCancel(core.WithFirstColdRange(goi.req.Context()))
	defer cancel()
	defer core.RR.Release(1)
	if offset < 0 {
		goi.lom.Unlock(false)
		goi.unlocked = true
		res, offset = goi.firstSuffixReader(ctx, bp, length)
	} else {
		res = bp.GetObjReader(ctx, goi.lom, offset, length, nil)
	}
	if res.R != nil {
		defer cmn.CloseRemote(res.R, goi.lom, 4, cos.ModAIS)
	}
	if goi.dpq.isS3 && bp.Provider() == apc.AIS && res.Range != nil && res.Range.Err == nil {
		oa := &res.Range.Attrs
		if tag, _ := oa.GetCustomKey(cmn.ETag); oa.Version() == "" || tag == "" {
			res.Range = nil // the regular fill supplies S3 object metadata
		}
	}
	data, code, err = firstRangeBody(&res, offset, length, goi.dpq.isS3, wholeType)
	throttle := isFirstRangeThrottle(ctx, res.ErrCode, res.Err)
	if throttle {
		core.RR.Throttle(goi.lom.Bprops(), cmn.GCO.Get(), res.ErrCode, res.Err)
		err = errors.ErrUnsupported
	}
	return res, offset, data, code, err
}

func firstRangeBody(res *core.GetReaderResult, offset, limit int64, isS3 bool, wholeType string) ([]byte, int, error) {
	if res.Err != nil {
		return nil, res.ErrCode, res.Err
	}
	info := res.Range
	if info == nil {
		return nil, 0, nil
	}
	if info.Err != nil {
		return nil, http.StatusBadGateway, info.Err
	}
	size := min(limit, info.Attrs.Size-offset)
	if res.R == nil || size <= 0 || (res.Size != cos.ContentLengthUnknown && res.Size != size) {
		return nil, http.StatusBadGateway, fmt.Errorf("invalid backend range at %d: body size %d, object size %d", offset, res.Size, info.Attrs.Size)
	}
	if isS3 {
		if modified, _ := info.Attrs.LastModifiedStr(); modified == "" {
			return nil, 0, nil // regular fill supplies the file modification time
		}
	}
	if info.Attrs.Size < firstRangeMinObject {
		return nil, 0, nil
	}
	if wholeType != cos.ChecksumNone {
		ck := info.Attrs.Checksum()
		if cos.NoneC(ck) || ck.Ty() != wholeType || ck.Validate() != nil {
			return nil, 0, nil // the regular fill supplies the whole-object checksum
		}
	}
	data := make([]byte, size)
	if _, err := io.ReadFull(res.R, data); err != nil {
		return nil, http.StatusBadGateway, fmt.Errorf("incomplete backend range: %w", err)
	}
	var extra [1]byte
	if _, err := io.ReadFull(res.R, extra[:]); err != io.EOF {
		if cmn.IsErrRemoteGetTimeout(err) {
			return nil, http.StatusGatewayTimeout, err
		}
		return nil, http.StatusBadGateway, fmt.Errorf("backend range did not end at byte %d", offset+size)
	}
	return data, 0, nil
}

func (goi *getOI) sendFirstRange(oa *cmn.ObjAttrs, data []byte, offset int64, wholeType string) error {
	size := int64(len(data))
	h := goi.w.Header()
	ck := cos.NoneCksum
	if wholeType != cos.ChecksumNone {
		ck = oa.Checksum()
	} else if !goi.dpq.isS3 && goi.lom.CksumConf().EnableReadRange && goi.lom.CksumType() != cos.ChecksumNone {
		var err error
		if ck, err = cos.ChecksumBytes(data, goi.lom.CksumType()); err != nil {
			return err
		}
	}
	rh := rsphdr{hdr: h, oa: oa, cksum: ck, size: size, s3: goi.dpq.isS3, ctype: true}
	rh.set()
	h.Set(cos.HdrContentRange, (htrange{Start: offset, Length: size}).contentRange(oa.Size))
	h.Set(cos.HdrAcceptRanges, "bytes")
	ktlsRetire(goi.ktls, h, size)
	goi.initWdl()
	goi.rget = true
	goi.w.WriteHeader(http.StatusPartialContent)
	buf, slab := goi.t.gmm.AllocSize(_txsize(size))
	defer slab.Free(buf)
	return goi.transmit(bytes.NewReader(data), buf, "", size, true)
}
