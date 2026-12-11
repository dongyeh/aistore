// Package ais: internal unit tests.
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: MIT
 */
package ais

import (
	"context"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/iotest"
	"time"

	"github.com/NVIDIA/aistore/api/apc"
	"github.com/NVIDIA/aistore/cmn"
	"github.com/NVIDIA/aistore/cmn/cos"
	"github.com/NVIDIA/aistore/core"
)

func TestFirstRangeAdmission(t *testing.T) {
	var s firstRangeState
	k := firstRangeKey{bid: 1, name: "bucket/object"}
	const span = 512 * 1024
	const w = int64(firstRangeWindow)
	tracked, first := s.begin(k, span, 0)
	if !tracked || !first {
		t.Fatal("missing first admission")
	}
	// Simulate an ordinary GET while the first client is still sending, after one TTL.
	s.housekeep(2 * w)
	tracked, first = s.begin(k, 0, 2*w)
	if !tracked || first || s.buffers != span {
		t.Fatal("active read was not retained")
	}
	s.release(span)
	s.finish(k, 2*w)
	s.housekeep(4 * w)
	if len(s.entries) != 1 {
		t.Fatal("ordinary fill expired while active")
	}
	s.finish(k, 4*w)
	tracked, first = s.begin(k, span, 5*w-1)
	if !tracked || first {
		t.Fatal("quiet window ended early")
	}
	s.finish(k, 5*w)
	_, first = s.begin(k, span, 6*w)
	if !first {
		t.Fatal("expired read suppressed")
	}
	s.finish(k, 6*w)
	s.release(span)
	s.housekeep(7 * w)
	if len(s.entries) != 0 || s.keyBytes != 0 || s.buffers != 0 {
		t.Fatal("reservation leak")
	}

	var wg sync.WaitGroup
	var admissions atomic.Int64
	for range 32 {
		wg.Go(func() {
			if _, admitted := s.begin(k, span, 8*w); admitted {
				admissions.Add(1)
				s.release(span)
			}
			s.finish(k, 8*w)
		})
	}
	wg.Wait()
	if e := s.entries[k]; e.refs != 0 || s.buffers != 0 || admissions.Load() != 1 {
		t.Fatal("inconsistent concurrent state")
	}
	other := firstRangeKey{bid: 2, name: k.name}
	if _, newKey := s.begin(other, span, 8*w); !newKey {
		t.Fatal("BID collision")
	}
}

func TestFirstRangeBudgets(t *testing.T) {
	k := firstRangeKey{name: "test"}
	for _, s := range []*firstRangeState{
		{buffers: firstRangeBufferBudget}, {keyBytes: firstRangeKeyBudget},
	} {
		if tracked, _ := s.begin(k, 1, 1); tracked {
			t.Fatal("over-budget attempt")
		}
	}
	var s firstRangeState
	s.entries = make(map[firstRangeKey]*firstRangeEntry, firstRangeEntries)
	for i := range firstRangeEntries {
		s.entries[firstRangeKey{bid: uint64(i)}] = &firstRangeEntry{refs: 1}
	}
	if tracked, _ := s.begin(k, 1, 1); tracked || len(s.entries) != firstRangeEntries {
		t.Fatal("full table displaced an active entry")
	}
}
func TestParseFirstRange(t *testing.T) {
	for _, span := range []string{"bytes=-0", "bytes=-", "bytes=--1", "bytes=-4194305", "bytes=-9223372036854775808", "bytes=0-", "bytes=1-0", "bytes=0-1,3-4", "bytes=0-4194304", "bytes=0-9223372036854775808", "bytes=+2-3"} {
		if length, _ := parseFirstRange(span); length != 0 {
			t.Fatal(span)
		}
	}
	for _, n := range []int64{1, 524288, firstRangeMax} {
		if length, offset := parseFirstRange("bytes=-" + strconv.FormatInt(n, 10)); length != n || offset != -n {
			t.Fatal(n, length, offset)
		}
	}
	if length, offset := parseFirstRange("bytes=1-4194304"); length != firstRangeMax || offset != 1 {
		t.Fatal(length, offset)
	}
}
func TestFirstRangeBody(t *testing.T) {
	for _, body := range []string{"short", "correct", "overlong"} {
		res := core.GetReaderResult{R: io.NopCloser(strings.NewReader(body)), Size: 7, Range: &core.RangeReadInfo{Attrs: cmn.ObjAttrs{Size: firstRangeMinObject}}}
		b, code, err := firstRangeBody(&res, 2, 7, false, cos.ChecksumNone)
		if body == "correct" {
			if err != nil || string(b) != body {
				t.Fatal(code, err)
			}
		} else if code != 502 || err == nil || b != nil {
			t.Fatal("accepted invalid body", body)
		}
	}
	t.Run("whole-object checksum", func(t *testing.T) {
		whole, err := cos.ChecksumBytes([]byte("a different, complete object"), cos.ChecksumMD5)
		if err != nil {
			t.Fatal(err)
		}
		for _, tc := range []struct {
			ck     *cos.Cksum
			direct bool
		}{{whole, true}, {nil, false}, {cos.NewCksum(cos.ChecksumOneXxh, "0123456789abcdef"), false}, {cos.NewCksum(cos.ChecksumMD5, "bad"), false}} {
			res := core.GetReaderResult{R: io.NopCloser(strings.NewReader("correct")), Size: 7, Range: &core.RangeReadInfo{Attrs: cmn.ObjAttrs{Size: firstRangeMinObject, Cksum: tc.ck}}}
			data, code, err := firstRangeBody(&res, 2, 7, false, cos.ChecksumMD5)
			if err != nil || code != 0 || (data != nil) != tc.direct {
				t.Fatalf("checksum %v: data %q, status %d, err %v", tc.ck, data, code, err)
			}
		}
	})
	t.Run("timeout waiting for EOF", func(t *testing.T) {
		timeout := cmn.NewErrRemoteGetTimeout(time.Second, 1)
		r := io.MultiReader(strings.NewReader("correct"), iotest.ErrReader(timeout))
		res := core.GetReaderResult{R: io.NopCloser(r), Size: 7, Range: &core.RangeReadInfo{Attrs: cmn.ObjAttrs{Size: firstRangeMinObject}}}
		b, code, err := firstRangeBody(&res, 2, 7, false, cos.ChecksumNone)
		if b != nil || code != http.StatusGatewayTimeout || err != timeout {
			t.Fatalf("got data %q, status %d, err %v", b, code, err)
		}
	})
	for _, code := range []int{429, 503} {
		if isFirstRangeThrottle(context.Background(), code, nil) || !isFirstRangeThrottle(core.WithFirstColdRange(t.Context()), code, nil) {
			t.Fatal(code)
		}
	}
}

func TestFirstSuffixPin(t *testing.T) {
	for _, tc := range []struct {
		provider, version, tag, native string
		want                           *core.ObjPin
	}{
		{apc.AWS, "version", "strong", "", &core.ObjPin{ETag: "strong"}},
		{apc.AWS, "version", `W/"weak"`, "", nil},
		{apc.AWS, "null", "", "", nil},
		{apc.GCP, "7", "opaque", "", &core.ObjPin{Version: "7"}},
		{apc.GCP, "0", "opaque", "", nil},
		{apc.Azure, "", "strong", "", &core.ObjPin{ETag: "strong"}},
		{apc.OCI, "", "strong", "", &core.ObjPin{ETag: "strong"}},
		{apc.OCI, "", "bad tag", "", nil},
		{apc.AIS, "custom", "opaque", "", nil},
		{apc.AIS, "custom", "opaque", "native", &core.ObjPin{Version: "native", ETag: "opaque"}},
	} {
		var oa cmn.ObjAttrs
		oa.SetVersion(tc.native)
		oa.SetCustomKey(cmn.VersionObjMD, tc.version)
		if tc.tag != "" {
			oa.SetCustomKey(cmn.ETag, tc.tag)
		}
		p := firstSuffixPin(tc.provider, &oa)
		if (p == nil) != (tc.want == nil) || (p != nil && *p != *tc.want) {
			t.Errorf("%s %q %q %q: got %v, want %+v", tc.provider, tc.version, tc.tag, tc.native, p, tc.want)
		}
	}
}
