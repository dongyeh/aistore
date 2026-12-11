//go:build etl

// Package ais: internal unit tests.
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: MIT
 */
package ais

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"
	"testing/synctest"
	"time"

	"github.com/NVIDIA/aistore/api/apc"
	"github.com/NVIDIA/aistore/cmn"
	"github.com/NVIDIA/aistore/cmn/cos"
	"github.com/NVIDIA/aistore/cmn/feat"
	"github.com/NVIDIA/aistore/core"
	"github.com/NVIDIA/aistore/core/meta"
	"github.com/NVIDIA/aistore/fs"
	"github.com/NVIDIA/aistore/res"
	"github.com/NVIDIA/aistore/tools/tassert"
)

type etlSourceBackend struct {
	core.Backend
	data  []byte
	reads []int64
}

func (*etlSourceBackend) Provider() string              { return apc.AIS }
func (*etlSourceBackend) MetricName(name string) string { return name }
func (b *etlSourceBackend) GetObjReader(_ context.Context, _ *core.LOM, offset, length int64, _ ...*core.ObjPin) (out core.GetReaderResult) {
	b.reads = append(b.reads, length)
	data := b.data
	if length > 0 {
		out.Range = &core.RangeReadInfo{Attrs: cmn.ObjAttrs{Size: int64(len(data))}}
		data = data[offset : offset+length]
	}
	out.R, out.Size = io.NopCloser(bytes.NewReader(data)), int64(len(data))
	return
}

func firstColdRangeTestBucket(t *testing.T, bp core.Backend) *meta.Bck {
	t.Helper()
	oldBMD, oldBPs, oldPub, oldRes := mockTarget.owner.bmd.get(), mockTarget.bps, g.netServ.pub, mockTarget.res
	t.Cleanup(func() {
		mockTarget.owner.bmd.put(oldBMD)
		mockTarget.bps, g.netServ.pub, mockTarget.res = oldBPs, oldPub, oldRes
	})
	mockTarget.bps, g.netServ.pub, mockTarget.res = backends{apc.AIS: bp}, &netServer{}, res.New()
	bck := meta.NewBck("etl-range-"+cos.GenUUID(), apc.AIS, cmn.Ns{UUID: "remote"})
	bmd := oldBMD.clone()
	bmd.add(bck, &cmn.Bprops{Features: feat.FirstColdRange, Cksum: cmn.CksumConf{Type: cos.ChecksumNone}})
	mockTarget.owner.bmd.put(bmd)
	for _, err := range fs.CreateBucket(bck.Bucket(), false) {
		tassert.CheckFatal(t, err)
	}

	// The test mountpath has no utilization sample and reports 100. Keep that
	// synthetic value below the fallback threshold for this test only.
	conf := cmn.GCO.BeginUpdate()
	high, maxWM := conf.Disk.DiskUtilHighWM, conf.Disk.DiskUtilMaxWM
	conf.Disk.DiskUtilHighWM, conf.Disk.DiskUtilMaxWM = 100, 101
	cmn.GCO.CommitUpdate(conf)
	t.Cleanup(func() {
		conf := cmn.GCO.BeginUpdate()
		conf.Disk.DiskUtilHighWM, conf.Disk.DiskUtilMaxWM = high, maxWM
		cmn.GCO.CommitUpdate(conf)
	})

	return bck
}

func TestFirstColdRangeETLSource(t *testing.T) {
	bp := &etlSourceBackend{data: make([]byte, firstRangeMinObject)}
	copy(bp.data[2:], "footer")
	bck := firstColdRangeTestBucket(t, bp)
	const obj = "source"
	req := httptest.NewRequest(http.MethodGet, "/", http.NoBody)
	req.Header.Set(cos.HdrRange, "bytes=2-7")
	// Prove that an ordinary GET can take the fast path before testing ETL.
	// Use another cold object so its first-read record cannot affect the ETL GET.
	control := core.AllocLOM("native-source")
	defer core.FreeLOM(control)
	native := httptest.NewRecorder()
	_, _, err := mockTarget.getObject(native, req, &dpq{}, bck, control)
	tassert.CheckFatal(t, err)
	tassert.Fatalf(t, native.Code == http.StatusPartialContent && native.Body.String() == "footer",
		"native control: status %d, body %q", native.Code, native.Body.String())
	tassert.Fatalf(t, len(bp.reads) == 1 && bp.reads[0] == 6, "native control: expected one 6-byte GET, got %v", bp.reads)
	bp.reads = nil

	w := httptest.NewRecorder()
	mockTarget.getObjectETL(w, req, &dpq{}, bck, obj)
	tassert.Fatalf(t, w.Code == http.StatusPartialContent && w.Body.String() == "footer",
		"status %d, body %q", w.Code, w.Body.String())
	tassert.Fatalf(t, len(bp.reads) == 1 && bp.reads[0] == 0, "expected one full GET, got read lengths %v", bp.reads)
	lom := &core.LOM{ObjName: obj}
	tassert.CheckFatal(t, lom.InitBck(bck))
	t.Cleanup(func() {
		_, err := mockTarget.EvictObject(lom)
		tassert.CheckError(t, err)
	})
	st, err := os.Stat(lom.FQN)
	tassert.CheckFatal(t, err)
	tassert.Fatalf(t, st.Size() == int64(len(bp.data)), "cached %d of %d bytes", st.Size(), len(bp.data))
}

type suffixFallbackBackend struct {
	etlSourceBackend
	head, proceed chan struct{}
}

func (b *suffixFallbackBackend) HeadObj(context.Context, *core.LOM, *http.Request) (*cmn.ObjAttrs, int, error) {
	close(b.head)
	<-b.proceed
	return nil, http.StatusForbidden, errors.New("HEAD forbidden")
}

func (b *suffixFallbackBackend) GetObjReader(_ context.Context, _ *core.LOM, _, length int64, _ ...*core.ObjPin) core.GetReaderResult {
	b.reads = append(b.reads, length)
	return core.GetReaderResult{Err: errors.New("unexpected backend GET"), ErrCode: http.StatusInternalServerError}
}

func TestFirstSuffixCancelWhileRelocking(t *testing.T) {
	for _, name := range []string{"absent", "published", "live"} {
		publish := name != "absent"
		t.Run(name, func(t *testing.T) {
			bp := &suffixFallbackBackend{}
			bp.data = []byte("xxfooter")
			bck := firstColdRangeTestBucket(t, bp)
			lom := core.AllocLOM("suffix-relock")
			defer core.FreeLOM(lom)
			tassert.CheckFatal(t, lom.InitBck(bck))
			lom.Bprops().WritePolicy.MD = apc.WriteDelayed
			publishedAt := time.Now().UnixNano()
			synctest.Test(t, func(t *testing.T) {
				bp.head, bp.proceed = make(chan struct{}), make(chan struct{})
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				req := httptest.NewRequestWithContext(ctx, http.MethodGet, "/", http.NoBody)
				req.Header.Set(cos.HdrRange, "bytes=-6")
				w := httptest.NewRecorder()
				done := make(chan struct{})
				go func() {
					defer close(done)
					obj := core.AllocLOM(lom.ObjName)
					defer core.FreeLOM(obj)
					mockTarget.getObject(w, req, &dpq{}, bck, obj)
				}()
				<-bp.head
				lom.Lock(true)
				close(bp.proceed)
				synctest.Wait() // HEAD returned; fallback is waiting for this writer
				if publish {
					w, err := lom.Create()
					tassert.CheckFatal(t, err)
					_, err = w.Write(bp.data)
					tassert.CheckFatal(t, err)
					tassert.CheckFatal(t, w.Close())
					lom.SetSize(int64(len(bp.data)))
					lom.SetAtimeUnix(publishedAt)
					tassert.CheckFatal(t, lom.PersistMain(false))
					_, err = lom.GetXattr(make([]byte, 4096))
					tassert.Fatalf(t, cos.IsErrXattrNotFound(err), "expected delayed metadata: %v", err)
				}
				if name == "live" {
					time.Sleep(2 * cos.PollSleepShort)
					select {
					case <-done:
						lom.Unlock(true)
						t.Fatal("live request stopped while writer held the lock")
					default:
					}
					lom.Unlock(true)
					<-done
					tassert.Fatalf(t, w.Code == http.StatusPartialContent && w.Body.String() == "footer" && len(bp.reads) == 0,
						"live fallback: HTTP %d, backend GETs %v", w.Code, bp.reads)
					return
				}
				cancel()
				synctest.Wait()
				select {
				case <-done:
				default:
					lom.Unlock(true)
					<-done
					t.Fatal("canceled handler waited for writer unlock")
				}
				key := firstRangeKey{bid: lom.Bprops().BID, name: lom.Uname()}
				entry := mockTarget.firstRanges.entries[key]
				released := entry != nil && entry.refs == 0
				status, reads := w.Code, len(bp.reads)
				lom.Unlock(true)
				tassert.Fatalf(t, released, "attempt reference still held before writer unlock")
				tassert.Fatalf(t, status == http.StatusRequestTimeout && reads == 0,
					"canceled fallback: HTTP %d, backend GET lengths %v", w.Code, bp.reads)
				if !publish {
					tassert.Fatalf(t, cos.IsNotExist(cos.Stat(lom.FQN)), "canceled fallback populated the cache")
				}
			})
			if publish {
				checkFilledRange(t, bck, lom.ObjName, &bp.etlSourceBackend, 0)
			}
		})
	}
}

type firstRangeWriteFailure struct {
	*httptest.ResponseRecorder
	beforeError func()
}

func (w firstRangeWriteFailure) Write([]byte) (int, error) {
	w.beforeError()
	return 0, errors.New("test writer failure")
}

func checkFilledRange(t *testing.T, bck *meta.Bck, object string, bp *etlSourceBackend, wantReads int) {
	t.Helper()
	lom := core.AllocLOM(object)
	defer core.FreeLOM(lom)
	tassert.CheckFatal(t, lom.InitBck(bck))
	tassert.CheckFatal(t, lom.Load(false, false))
	tassert.Fatalf(t, lom.Lsize() == int64(len(bp.data)), "cached metadata size %d", lom.Lsize())
	req := httptest.NewRequest(http.MethodGet, "/", http.NoBody)
	req.Header.Set(cos.HdrRange, "bytes=2-7")
	w := httptest.NewRecorder()
	mockTarget.getObject(w, req, &dpq{}, bck, lom)
	tassert.Fatalf(t, w.Code == http.StatusPartialContent && w.Body.String() == "footer" && len(bp.reads) == wantReads, "hot read: HTTP %d, body length %d, backend reads %v", w.Code, w.Body.Len(), bp.reads)
}

func fillWhileProbing(t *testing.T, bck *meta.Bck, object string, bp *etlSourceBackend) {
	t.Helper()
	lom := core.AllocLOM(object)
	defer core.FreeLOM(lom)
	req := httptest.NewRequest(http.MethodGet, "/", http.NoBody)
	req.Header.Set(cos.HdrRange, "bytes=2-7")
	w := httptest.NewRecorder()
	mockTarget.getObject(w, req, &dpq{}, bck, lom)
	tassert.Fatalf(t, w.Code == http.StatusPartialContent && w.Body.String() == "footer" && len(bp.reads) > 0 && bp.reads[len(bp.reads)-1] == 0, "fill: HTTP %d, reads %v", w.Code, bp.reads)
	_, err := lom.GetXattr(make([]byte, 4096))
	tassert.Fatalf(t, cos.IsErrXattrNotFound(err), "metadata already on disk or unexpected error: %v", err)
}

func TestFirstRangeWriteErrorPreservesFill(t *testing.T) {
	bp := &etlSourceBackend{data: make([]byte, firstRangeMinObject)}
	copy(bp.data[2:], "footer")
	bck := firstColdRangeTestBucket(t, bp)
	const obj = "send-error"
	lom := core.AllocLOM(obj)
	defer core.FreeLOM(lom)
	tassert.CheckFatal(t, lom.InitBck(bck))
	lom.Bprops().WritePolicy.MD = apc.WriteDelayed
	req := httptest.NewRequest(http.MethodGet, "/", http.NoBody)
	req.Header.Set(cos.HdrRange, "bytes=2-7")
	w := firstRangeWriteFailure{httptest.NewRecorder(), func() { fillWhileProbing(t, bck, obj, bp) }}
	mockTarget.getObject(w, req, &dpq{}, bck, lom)
	tassert.Fatalf(t, len(bp.reads) == 2 && bp.reads[0] == 6 && bp.reads[1] == 0, "reads: %v", bp.reads)
	checkFilledRange(t, bck, obj, bp, 2)
}

type firstSuffixHeadFunc struct {
	etlSourceBackend
	head func()
}

func (b *firstSuffixHeadFunc) HeadObj(context.Context, *core.LOM, *http.Request) (*cmn.ObjAttrs, int, error) {
	b.head()
	return nil, http.StatusInternalServerError, errors.New("test metadata service failure")
}

func TestFirstSuffixHeadErrorPreservesFill(t *testing.T) {
	bp := &firstSuffixHeadFunc{etlSourceBackend: etlSourceBackend{data: make([]byte, firstRangeMinObject)}}
	copy(bp.data[2:], "footer")
	bck := firstColdRangeTestBucket(t, bp)
	const obj = "head-error"
	lom := core.AllocLOM(obj)
	defer core.FreeLOM(lom)
	tassert.CheckFatal(t, lom.InitBck(bck))
	lom.Bprops().WritePolicy.MD = apc.WriteDelayed
	bp.head = func() { fillWhileProbing(t, bck, obj, &bp.etlSourceBackend) }
	req := httptest.NewRequest(http.MethodGet, "/", http.NoBody)
	req.Header.Set(cos.HdrRange, "bytes=-6")
	w := httptest.NewRecorder()
	mockTarget.getObject(w, req, &dpq{}, bck, lom)
	tassert.Fatalf(t, w.Code == http.StatusInternalServerError, "suffix HEAD error returned %d", w.Code)
	checkFilledRange(t, bck, obj, &bp.etlSourceBackend, 1)
}

func TestFirstSuffixReleasesReservations(t *testing.T) {
	bp := &firstSuffixHeadFunc{}
	bck := firstColdRangeTestBucket(t, bp)
	lom := core.AllocLOM("reservation-cleanup")
	defer core.FreeLOM(lom)
	tassert.CheckFatal(t, lom.InitBck(bck))
	before := core.RR.Inflight()
	s := &mockTarget.firstRanges
	key := firstRangeKey{bid: lom.Bprops().BID, name: lom.Uname()}
	buffers := s.buffers
	sentinel := errors.New("test backend stopped")
	bp.head = func() {
		tassert.Fatalf(t, core.RR.Inflight() == before+1 && s.buffers == buffers+6 && s.entries[key].refs == 1, "reservation not acquired")
		panic(sentinel)
	}
	req := httptest.NewRequest(http.MethodGet, "/", http.NoBody)
	req.Header.Set(cos.HdrRange, "bytes=-6")
	func() {
		defer func() { tassert.Fatalf(t, recover() == sentinel, "did not reach backend") }()
		mockTarget.getObject(httptest.NewRecorder(), req, &dpq{}, bck, lom)
	}()
	entry := s.entries[key]
	tassert.Fatalf(t, core.RR.Inflight() == before && s.buffers == buffers && entry.refs == 0 && entry.expires > 0, "reader %d buffers %d entry %+v", core.RR.Inflight(), s.buffers, entry)
	s.housekeep(entry.expires)
	tassert.Fatalf(t, s.entries[key] == nil, "completed entry did not expire")
}
