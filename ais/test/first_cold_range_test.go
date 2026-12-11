// Package integration_test.
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: MIT
 */
package integration_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"path"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/NVIDIA/aistore/api"
	"github.com/NVIDIA/aistore/api/apc"
	"github.com/NVIDIA/aistore/cmn"
	"github.com/NVIDIA/aistore/cmn/cos"
	"github.com/NVIDIA/aistore/cmn/feat"
	"github.com/NVIDIA/aistore/core/meta"
	"github.com/NVIDIA/aistore/tools"
	"github.com/NVIDIA/aistore/tools/tassert"
)

func TestFirstColdRange(t *testing.T) {
	tools.CheckSkip(t, &tools.SkipTestArgs{RequiredDeployment: tools.ClusterTypeLocal})
	const n = 32 * cos.MiB
	const modified = "Mon, 02 Jan 2006 15:04:05 GMT"
	data := make([]byte, n)
	for i := range data {
		data[i] = byte(i % 251)
	}
	wholeSum := cos.ChecksumB2S(data, cos.ChecksumOneXxh)
	smap := meta.Smap{Pmap: make(meta.NodeMap), Tmap: make(meta.NodeMap), UUID: cos.GenUUID(), Version: 1}
	type event struct {
		span string
		sent int
	}
	var mu sync.Mutex
	ledger := make(map[string][]event)
	getEvents := func(key string) []event { mu.Lock(); defer mu.Unlock(); return slices.Clone(ledger[key]) }
	type cancelGate struct{ started, canceled chan struct{} }
	cancels := map[string]cancelGate{
		"cancel":        {make(chan struct{}), make(chan struct{})},
		"suffix-cancel": {make(chan struct{}), make(chan struct{})},
	}
	waitFor := func(ch <-chan struct{}) {
		t.Helper()
		select {
		case <-ch:
		case <-time.After(15 * time.Second):
			t.Fatal("timed out waiting for origin")
		}
	}
	type probeGate struct {
		started chan context.Context
		release chan struct{}
		calls   atomic.Int32
	}
	gates := map[string]*probeGate{
		"suffix-overlap-head": {started: make(chan context.Context, 1), release: make(chan struct{})},
		"suffix-overlap-get":  {started: make(chan context.Context, 1), release: make(chan struct{})},
	}
	var rangeErrorHeads, suffixHeads atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == apc.URLPathDae.S:
			w.Header().Set(cos.HdrContentType, cos.ContentJSON)
			_ = json.NewEncoder(w).Encode(&smap)
			return
		case strings.HasPrefix(r.URL.Path, apc.URLPathBuckets.S):
			w.Header().Set(apc.HdrBucketProps, "{}")
			return
		}
		key := path.Base(r.URL.Path)
		span := r.Header.Get(cos.HdrRange)
		size := int64(n)
		switch key {
		case "empty":
			size = 0
		case "small":
			size = 8 * cos.MiB
		}
		if key == "suffix-replaced" && r.Method != http.MethodHead {
			w.Header().Set(apc.HdrObjVersion, "2")
		} else if key != "unversioned" && key != "s3-unversioned" && key != "suffix-unversioned" {
			w.Header().Set(apc.HdrObjVersion, "1")
		}
		switch key {
		case "suffix-s3", "s3-first-true", "same-bucket", "s3-unversioned", "version-only", "s3-whole-checksum":
			w.Header().Add(apc.HdrObjCustomMD, cmn.ETag+"=origin-etag")
		}
		if key != "version-only" {
			w.Header().Add(apc.HdrObjCustomMD, cos.HdrLastModified+"="+modified)
		}
		if g, ok := gates[key]; ok && ((key == "suffix-overlap-head" && r.Method == http.MethodHead) ||
			(key == "suffix-overlap-get" && span == cmn.MakeRangeHdr(n-512*cos.KiB, 512*cos.KiB))) {
			if g.calls.Add(1) == 1 {
				g.started <- r.Context()
			}
			select {
			case <-g.release:
			case <-r.Context().Done():
				return
			}
			if r.Method == http.MethodHead {
				w.WriteHeader(http.StatusForbidden) // the suffix must retry against the now-resident object
				return
			}
		}
		if r.Method == http.MethodHead {
			switch key {
			case "past-end", "sized-416", "empty", "unknown-size", "inconsistent-size":
				rangeErrorHeads.Add(1)
			}
			if strings.HasPrefix(key, "suffix-") {
				suffixHeads.Add(1)
			}
			if key == "suffix-get-only" || key == "suffix-denied" {
				w.WriteHeader(http.StatusForbidden)
				return
			}
			if key == "suffix-not-present" {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			if key == "suffix-resized" {
				size = n/2 + 17 // The new version counter repeats after delete/recreate.
			}
			w.Header().Set(cos.HdrContentLength, strconv.FormatInt(size, 10))
			return
		}
		if key == "suffix-denied" {
			mu.Lock()
			ledger[key] = append(ledger[key], event{span, 0})
			mu.Unlock()
			w.WriteHeader(http.StatusForbidden)
			return
		}
		if gate, ok := cancels[key]; ok && span != "" {
			close(gate.started)
			<-r.Context().Done()
			mu.Lock()
			ledger[key] = append(ledger[key], event{span, 0})
			mu.Unlock()
			close(gate.canceled)
			return
		}
		start, end, code := int64(0), size-1, 200
		if span != "" && key != "ignored" {
			if _, err := fmt.Sscanf(span, "bytes=%d-%d", &start, &end); err != nil || start < 0 || start >= size || end < start {
				mu.Lock()
				ledger[key] = append(ledger[key], event{span, 0})
				mu.Unlock()
				switch key {
				case "sized-416", "empty":
					w.Header().Set(cos.HdrContentRange, fmt.Sprintf("bytes */%d", size))
				case "inconsistent-size":
					w.Header().Set(cos.HdrContentRange, fmt.Sprintf("bytes */%d", size+1))
				}
				w.WriteHeader(416)
				return
			}
			end = min(end, size-1)
			if key == "object-checksum" {
				// A remote AIS bucket can return a checksum for just this range.
				w.Header().Set(apc.HdrObjCksumType, cos.ChecksumOneXxh)
				w.Header().Set(apc.HdrObjCksumVal, cos.ChecksumB2S(data[start:end+1], cos.ChecksumOneXxh))
			}
			code = 206
			if key == "malformed" {
				w.Header().Set(cos.HdrContentRange, "bytes bad")
			} else {
				w.Header().Set(cos.HdrContentRange, fmt.Sprintf("bytes %d-%d/%d", start, end, size))
			}
		}
		if span != "" && key == "throttle" {
			w.Header().Del(cos.HdrContentRange)
			w.WriteHeader(503)
			mu.Lock()
			ledger[key] = append(ledger[key], event{span, 0})
			mu.Unlock()
			return
		}
		if strings.HasPrefix(key, "chunked-") && code == 206 {
			w.WriteHeader(code)
			w.(http.Flusher).Flush() // send headers without Content-Length
			switch key {
			case "chunked-short":
				end--
			case "chunked-long":
				end++
			}
		} else {
			w.Header().Set(cos.HdrContentLength, strconv.FormatInt(end-start+1, 10))
			w.WriteHeader(code)
		}
		wrote, _ := w.Write(data[start : end+1])
		mu.Lock()
		ledger[key] = append(ledger[key], event{span, wrote})
		mu.Unlock()
	}))
	t.Cleanup(server.Close)
	bp := tools.BaseAPIParams(tools.RandomProxyURL(t))
	alias := "first-range-" + cos.GenUUID()
	tassert.CheckFatal(t, api.AttachRemoteAIS(bp, alias, server.URL))
	t.Cleanup(func() { tassert.CheckError(t, api.DetachRemoteAIS(bp, alias)) })
	newBucket := func(name string) cmn.Bck {
		t.Helper()
		b := cmn.Bck{Name: name, Provider: apc.AIS, Ns: cmn.Ns{UUID: smap.UUID}}
		_, err := api.HeadBucket(bp, b, false)
		tassert.CheckFatal(t, err)
		t.Cleanup(func() { tassert.CheckError(t, api.EvictRemoteBucket(bp, b, false)) })
		return b
	}
	bck := newBucket(alias)
	setFlag := func(bck cmn.Bck, flags feat.Flags, ty string, rangeSum bool) {
		_, err := api.SetBucketProps(bp, bck, &cmn.BpropsToSet{Features: &flags, Cksum: &cmn.CksumConfToSet{Type: &ty, EnableReadRange: &rangeSum, ValidateColdGet: apc.Ptr(false)}})
		tassert.CheckFatal(t, err)
		p, err := api.HeadBucket(bp, bck, false)
		tassert.CheckFatal(t, err)
		tassert.Fatalf(t, p.Features == flags, "unexpected bucket features %v", p.Features)
	}
	nativeURL := func(bck cmn.Bck, key string) string {
		return bp.URL + apc.URLPathObjects.S + "/" + bck.Name + "/" + key + "?" + bck.AddToQuery(nil).Encode()
	}
	readRangeCtx := func(ctx context.Context, bck cmn.Bck, key string, s3 bool, span string, start, length, total int64, want int) string {
		t.Helper()
		uri := nativeURL(bck, key)
		if s3 {
			uri = bp.URL + apc.URLPathS3.S + "/" + bck.Name + "/" + key
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, uri, http.NoBody)
		tassert.CheckFatal(t, err)
		api.SetAuxHeaders(req, &bp)
		if span != "" {
			req.Header.Set(cos.HdrRange, span)
		}
		resp, err := bp.Client.Do(req)
		if err != nil {
			t.Fatalf("%s GET: %v (context: %v)", key, err, context.Cause(ctx))
		}
		body, err := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		tassert.Fatalf(t, err == nil, "%s reading GET: %v (context: %v)", key, err, context.Cause(ctx))
		if resp.StatusCode != want {
			t.Fatalf("%s s3=%t: status %d want %d, body prefix %q", key, s3, resp.StatusCode, want, body[:min(len(body), 512)])
		}
		if want == http.StatusOK {
			tassert.Fatalf(t, bytes.Equal(body, data[:total]), "incorrect full body for %s", key)
		}
		if want == 416 {
			var expected string
			if total >= 0 {
				expected = fmt.Sprintf("bytes */%d", total)
			}
			tassert.Fatalf(t, resp.Header.Get(cos.HdrContentRange) == expected, "bad 416 headers: %v", resp.Header)
		}
		if want == 206 {
			if key == "other-bucket" {
				tassert.Fatalf(t, resp.Header.Get(apc.HdrObjCksumType) == "" && resp.Header.Get(apc.HdrObjCksumVal) == "", "unexpected checksum: %v", resp.Header)
			}
			if !s3 && (key == "off" || key == "object-checksum" || key == "s3-first-false") {
				wantSum := wholeSum
				if key == "s3-first-false" {
					wantSum = cos.ChecksumB2S(body, cos.ChecksumOneXxh)
				}
				tassert.Fatalf(t, resp.Header.Get(apc.HdrObjCksumType) == cos.ChecksumOneXxh && resp.Header.Get(apc.HdrObjCksumVal) == wantSum,
					"%s: expected checksum %s, headers %v", key, wantSum, resp.Header)
			}
			if s3 && key == "version-only" {
				_, err := http.ParseTime(resp.Header.Get(cos.HdrLastModified))
				tassert.CheckFatal(t, err)
			} else if s3 {
				tassert.Fatalf(t, resp.Header.Get(cos.HdrLastModified) == modified, "S3 Last-Modified %q, want %q", resp.Header.Get(cos.HdrLastModified), modified)
			}
			tassert.Fatalf(t, resp.Header.Get(cos.HdrContentRange) == fmt.Sprintf("bytes %d-%d/%d", start, start+length-1, total), "bad Content-Range: %v", resp.Header)
			tassert.Fatalf(t, bytes.Equal(body, data[start:start+length]), "incorrect body for %s", key)
		}
		return resp.Header.Get(cos.HdrETag)
	}
	readRange := func(bck cmn.Bck, key string, s3 bool, span string, start, length, total int64, want int) string {
		t.Helper()
		return readRangeCtx(t.Context(), bck, key, s3, span, start, length, total, want)
	}
	read := func(bck cmn.Bck, key string, s3 bool, start, length, total int64, want int) string {
		t.Helper()
		return readRange(bck, key, s3, cmn.MakeRangeHdr(start, length), start, length, total, want)
	}
	waitEvents := func(key string, count int) []event {
		events := getEvents(key)
		for deadline := time.Now().Add(time.Second); len(events) < count && time.Now().Before(deadline); {
			time.Sleep(time.Millisecond)
			events = getEvents(key)
		}
		return events
	}
	isPresent := func(bck cmn.Bck, key string) bool {
		t.Helper()
		_, err := api.HeadObjectV2(bp, bck, key, apc.GetPropsName, api.HeadArgs{FltPresence: apc.FltPresentNoProps, Silent: true})
		if cmn.IsStatusNotFound(err) {
			return false
		}
		if err != nil {
			t.Fatalf("presence HEAD for %s: %v", key, err)
		}
		return true
	}
	check := func(bck cmn.Bck, key string, present bool, want ...event) {
		t.Helper()
		events := waitEvents(key, len(want))
		got := isPresent(bck, key)
		t.Logf("%s source=%v present=%t", key, events, got)
		tassert.Fatalf(t, got == present && slices.Equal(events, want), "unexpected ledger or presence, want %v %t", want, present)
	}
	const p, q = 512 * cos.KiB, 256 * cos.KiB
	setFlag(bck, 0, cos.ChecksumOneXxh, false)
	read(bck, "off", false, n-p, p, n, 206)
	check(bck, "off", true, event{"", n})
	setFlag(bck, feat.FirstColdRange, cos.ChecksumOneXxh, false)
	read(bck, "object-checksum", false, n-p, p, n, 206)
	ckEvents := waitEvents("object-checksum", 2)
	tassert.Fatalf(t, len(ckEvents) == 2 && slices.Contains(ckEvents, event{"", n}) &&
		slices.ContainsFunc(ckEvents, func(e event) bool { return e.span == cmn.MakeRangeHdr(n-p, p) && e.sent <= p }) && isPresent(bck, "object-checksum"), "checksum fill: %v", ckEvents)
	read(bck, "object-checksum", false, n-p, p, n, 206)
	check(bck, "object-checksum", true, ckEvents...)
	read(bck, "s3-whole-checksum", true, n-p, p, n, 206)
	check(bck, "s3-whole-checksum", false, event{cmn.MakeRangeHdr(n-p, p), p})
	setFlag(bck, feat.FirstColdRange, cos.ChecksumOneXxh, true)
	for _, key := range []string{"suffix-native", "suffix-s3"} {
		s3 := key == "suffix-s3"
		heads := suffixHeads.Load()
		readRange(bck, key, s3, "bytes=-524288", n-p, p, n, 206)
		probe := event{cmn.MakeRangeHdr(n-p, p), p}
		check(bck, key, false, probe)
		read(bck, key, !s3, n-p-q, q, n, 206)
		check(bck, key, true, probe, event{"", n})
		tassert.Fatalf(t, suffixHeads.Load() == heads+1, "%s: expected one source HEAD", key)
	}
	// A later GET must finish its fill while the first suffix is still at the origin.
	for _, key := range []string{"suffix-overlap-head", "suffix-overlap-get"} {
		func() {
			g := gates[key]
			release := sync.OnceFunc(func() { close(g.release) })
			defer release()
			req, err := http.NewRequestWithContext(t.Context(), http.MethodGet, nativeURL(bck, key), http.NoBody)
			tassert.CheckFatal(t, err)
			api.SetAuxHeaders(req, &bp)
			req.Header.Set(cos.HdrRange, "bytes=-524288")
			done := make(chan error, 1)
			go func() {
				resp, err := bp.Client.Do(req)
				if err == nil {
					body, readErr := io.ReadAll(resp.Body)
					resp.Body.Close()
					err = readErr
					if err == nil && (resp.StatusCode != 206 || !bytes.Equal(body, data[n-p:]) ||
						resp.Header.Get(cos.HdrContentRange) != fmt.Sprintf("bytes %d-%d/%d", n-p, n-1, n)) {
						err = fmt.Errorf("%s: unexpected suffix response %s (%d bytes)", key, resp.Status, len(body))
					}
				}
				done <- err
			}()
			var probe context.Context
			select {
			case probe = <-g.started:
			case <-time.After(15 * time.Second):
				t.Fatalf("%s: probe did not reach origin", key)
			}
			// The second GET must finish within the lifetime of the original, unreleased probe.
			second, cancel := context.WithTimeoutCause(probe, 10*time.Second, errors.New("second GET blocked while original suffix probe was held"))
			defer cancel()
			if key == "suffix-overlap-head" {
				readRangeCtx(second, bck, key, false, "", 0, n, n, http.StatusOK)
			} else {
				readRangeCtx(second, bck, key, false, cmn.MakeRangeHdr(0, q), 0, q, n, http.StatusPartialContent)
			}
			tassert.Fatalf(t, probe.Err() == nil, "%s: probe ended before second GET completed", key)
			check(bck, key, true, event{"", n})
			release()
			tassert.CheckFatal(t, <-done)
			tassert.Fatalf(t, g.calls.Load() == 1, "%s: origin received %d probes", key, g.calls.Load())
			if key == "suffix-overlap-get" {
				check(bck, key, true, event{"", n}, event{cmn.MakeRangeHdr(n-p, p), p})
			} else {
				check(bck, key, true, event{"", n}) // fallback used the other GET's fill
			}
		}()
	}
	for _, key := range []string{"suffix-unversioned", "suffix-not-present", "suffix-get-only"} {
		heads := suffixHeads.Load()
		readRange(bck, key, false, "bytes=-524288", n-p, p, n, 206)
		check(bck, key, true, event{"", n})
		tassert.Fatalf(t, suffixHeads.Load() == heads+1, "%s: expected one source HEAD", key)
	}
	heads := suffixHeads.Load()
	readRange(bck, "suffix-denied", false, "bytes=-524288", n-p, p, n, http.StatusForbidden)
	check(bck, "suffix-denied", false, event{"", 0})
	tassert.Fatalf(t, suffixHeads.Load() == heads+1, "expected one forbidden source HEAD")
	// The revision changes between HEAD and GET without changing the size.
	readRange(bck, "suffix-replaced", false, "bytes=-524288", n-p, p, n, 206)
	replaced := waitEvents("suffix-replaced", 2)
	probed := slices.ContainsFunc(replaced, func(e event) bool { return e.span == cmn.MakeRangeHdr(n-p, p) && e.sent <= p })
	tassert.Fatalf(t, len(replaced) == 2 && probed && slices.Contains(replaced, event{"", n}) && isPresent(bck, "suffix-replaced"), "changed revision: %v", replaced)
	readRange(bck, "suffix-resized", false, "bytes=-524288", n-p, p, n, 206)
	resized := waitEvents("suffix-resized", 2)
	oldOffset := cmn.MakeRangeHdr(n/2+17-p, p)
	tassert.Fatalf(t, len(resized) == 2 && slices.ContainsFunc(resized, func(e event) bool { return e.span == oldOffset && e.sent <= p }) && slices.Contains(resized, event{"", n}) && isPresent(bck, "suffix-resized"), "same revision, changed size: %v", resized)

	for _, s3 := range []bool{false, true} {
		key := fmt.Sprintf("s3-first-%t", s3)
		probe := event{cmn.MakeRangeHdr(n-p, p), p}
		firstTag := read(bck, key, s3, n-p, p, n, 206)
		check(bck, key, false, probe)
		read(bck, key, !s3, n-p-q, q, n, 206)
		check(bck, key, true, probe, event{"", n})
		hotTag := read(bck, key, s3, n-p, p, n, 206)
		if s3 {
			tassert.Fatalf(t, firstTag == `"origin-etag"`, "first ETag %q", firstTag)
			tassert.Fatalf(t, hotTag == firstTag, "first ETag %q, cached %q", firstTag, hotTag)
			t.Logf("stored ETag: first %q, cached %q", firstTag, hotTag)
		}
		check(bck, key, true, probe, event{"", n})
	}
	// A native version without a stored ETag needs the regular fill for S3.
	const noTag = "version-no-etag"
	firstTag := read(bck, noTag, true, n-p, p, n, 206)
	fallback := waitEvents(noTag, 2)
	hasRange := slices.ContainsFunc(fallback, func(e event) bool { return e.span == cmn.MakeRangeHdr(n-p, p) && e.sent <= p })
	tassert.Fatalf(t, len(fallback) == 2 && hasRange && slices.Contains(fallback, event{"", n}) && isPresent(bck, noTag), "missing ETag fallback: %v", fallback)
	hotTag := read(bck, noTag, true, n-p, p, n, 206)
	tassert.Fatalf(t, firstTag != "" && firstTag == hotTag, "first ETag %q, cached %q", firstTag, hotTag)
	t.Logf("fill-derived ETag: first %q, cached %q", firstTag, hotTag)
	check(bck, noTag, true, fallback...)
	// Cancel an in-flight source GET. The next reader must be able to fill the object.
	for _, tc := range []struct{ key, span, origin string }{
		{"cancel", cmn.MakeRangeHdr(0, p), cmn.MakeRangeHdr(0, p)},
		{"suffix-cancel", "bytes=-524288", cmn.MakeRangeHdr(n-p, p)},
	} {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, nativeURL(bck, tc.key), http.NoBody)
		tassert.CheckFatal(t, err)
		api.SetAuxHeaders(req, &bp)
		req.Header.Set(cos.HdrRange, tc.span)
		ended := make(chan error, 1)
		go func() {
			resp, er := bp.Client.Do(req)
			if resp != nil {
				_ = resp.Body.Close()
			}
			ended <- er
		}()
		waitFor(cancels[tc.key].started)
		cancel()
		waitFor(cancels[tc.key].canceled)
		if err = <-ended; err == nil {
			t.Fatal("canceled request succeeded")
		}
		check(bck, tc.key, false, event{tc.origin, 0})
		read(bck, tc.key, true, 0, q, n, 206)
		check(bck, tc.key, true, event{tc.origin, 0}, event{"", n})
	}

	// Withhold reads on a small TCP receive window. The other API can complete a
	// normal fill while the first response body is still outstanding.
	slowCtx, stop := context.WithTimeout(t.Context(), 90*time.Second)
	defer stop()
	slowClient := *bp.Client
	tr := slowClient.Transport.(*http.Transport).Clone()
	dial := tr.DialContext
	tr.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		conn, er := dial(ctx, network, addr)
		if er == nil {
			if er = conn.(*net.TCPConn).SetReadBuffer(64 * cos.KiB); er != nil {
				cos.Close(conn)
				return nil, er
			}
		}
		return conn, er
	}
	defer tr.CloseIdleConnections()
	slowClient.Transport = tr
	req, err := http.NewRequestWithContext(slowCtx, http.MethodGet, nativeURL(bck, "overlap"), http.NoBody)
	tassert.CheckFatal(t, err)
	api.SetAuxHeaders(req, &bp)
	const big = 4 * cos.MiB
	req.Header.Set(cos.HdrRange, cmn.MakeRangeHdr(0, big))
	slow, err := slowClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer slow.Body.Close()
	tassert.Fatalf(t, slow.StatusCode == 206, "slow first read: %s", slow.Status)
	read(bck, "overlap", true, big, q, n, 206)
	check(bck, "overlap", true, event{cmn.MakeRangeHdr(0, big), big}, event{"", n})
	out, err := io.ReadAll(slow.Body)
	tassert.CheckFatal(t, err)
	tassert.Fatalf(t, bytes.Equal(out, data[:big]), "slow client body differs")
	read(bck, "small", false, 0, p, 8*cos.MiB, 206)
	// The target can close the probe early, so the two handlers may finish in either order.
	events := waitEvents("small", 2)
	hasProbe := slices.ContainsFunc(events, func(e event) bool { return e.span == cmn.MakeRangeHdr(0, p) && e.sent <= p })
	tassert.Fatalf(t, len(events) == 2 && hasProbe && slices.Contains(events, event{"", 8 * cos.MiB}), "small fallback: %v", events)
	tassert.Fatalf(t, isPresent(bck, "small"), "small fallback did not fill the cache")
	t.Logf("small source=%v", events)
	for _, key := range []string{"chunked-exact", "unversioned"} {
		read(bck, key, false, 2, p, n, 206)
		check(bck, key, false, event{cmn.MakeRangeHdr(2, p), p})
	}
	read(bck, "s3-unversioned", true, 2, p, n, 206)
	tassert.Fatalf(t, isPresent(bck, "s3-unversioned"), "unversioned S3 fallback did not fill")
	for _, tc := range []struct {
		key  string
		sent int
	}{{"chunked-short", p - 1}, {"chunked-long", p + 1}} {
		read(bck, tc.key, false, 2, p, n, 502)
		check(bck, tc.key, false, event{cmn.MakeRangeHdr(2, p), tc.sent})
	}
	read(bck, "ignored", false, 0, p, n, 206)
	tassert.Fatalf(t, isPresent(bck, "ignored"), "ignored Range did not fill the cache")
	read(bck, "malformed", false, 0, p, n, 502)
	tassert.Fatalf(t, !isPresent(bck, "malformed"), "malformed 206 populated the cache")
	for _, tc := range []struct {
		key         string
		start, size int64
		s3          bool
	}{
		{"past-end", n, -1, false},
		{"empty", 0, 0, true},
		{"sized-416", n, n, false},
		{"unknown-size", n, -1, true},
		{"inconsistent-size", n, -1, false},
	} {
		heads := rangeErrorHeads.Load()
		read(bck, tc.key, tc.s3, tc.start, 1, tc.size, 416)
		tassert.Fatalf(t, rangeErrorHeads.Load() == heads, "%s: unexpected HEAD after 416", tc.key)
		check(bck, tc.key, false, event{cmn.MakeRangeHdr(tc.start, 1), 0})
	}
	reject := event{cmn.MakeRangeHdr(n, 1), 0}
	read(bck, "past-end", true, n, 1, n, 416)
	check(bck, "past-end", true, reject, event{"", n})
	read(bck, "unknown-size", false, n-1, 1, n, 206)
	check(bck, "unknown-size", true, reject, event{"", n})
	read(bck, "version-only", true, n-p, p, n, 206)
	tassert.Fatalf(t, isPresent(bck, "version-only"), "missing modification time did not trigger a fill")
	other := newBucket(alias + "-other")
	setFlag(other, feat.FirstColdRange, cos.ChecksumNone, false)
	_, err = api.SetBucketProps(bp, bck, &cmn.BpropsToSet{RateLimit: &cmn.RateLimitConfToSet{Backend: &cmn.AdaptiveToSet{OnDemand: apc.Ptr(true), NumRetries: apc.Ptr(2)}}})
	tassert.CheckFatal(t, err)
	read(bck, "throttle", false, 0, p, n, 206)
	check(bck, "throttle", true, event{cmn.MakeRangeHdr(0, p), 0}, event{"", n})
	// The throttled bucket uses its own backend limiter. A new key can still qualify.
	read(other, "other-bucket", false, 0, p, n, 206)
	check(other, "other-bucket", false, event{cmn.MakeRangeHdr(0, p), p})
	read(bck, "same-bucket", true, 0, p, n, 206)
	check(bck, "same-bucket", false, event{cmn.MakeRangeHdr(0, p), p})
}
