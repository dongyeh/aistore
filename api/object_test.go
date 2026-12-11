// Package api_test contains tests for the public Go API.
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: MIT
 */
package api_test

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"testing/synctest"
	"time"

	"github.com/NVIDIA/aistore/api"
	"github.com/NVIDIA/aistore/api/apc"
	"github.com/NVIDIA/aistore/cmn"
	"github.com/NVIDIA/aistore/tools/tassert"
)

type contextCancelHandler struct {
	canceled chan struct{}
	release  chan struct{}
	calls    atomic.Int64
}

func (h *contextCancelHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Length", "1")
	w.Header().Set(apc.HdrObjVersion, "1")
	w.WriteHeader(http.StatusOK)
	if h.calls.Add(1) == 1 {
		_, _ = w.Write([]byte{'x'})
		return
	}
	w.(http.Flusher).Flush()
	select {
	case <-r.Context().Done():
		close(h.canceled)
	case <-h.release:
	}
}

func TestGetObjectReaderContextCancellation(t *testing.T) {
	h := &contextCancelHandler{
		canceled: make(chan struct{}),
		release:  make(chan struct{}),
	}
	srv := httptest.NewServer(h)
	defer srv.Close()
	defer close(h.release)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	client := cmn.NewClient(cmn.TransportArgs{})
	defer client.CloseIdleConnections()
	bp := api.BaseParams{Client: client, URL: srv.URL}
	bck := cmn.Bck{Name: "bucket", Provider: apc.AIS}
	warmup, size, err := api.GetObjectReader(bp, bck, "object", nil)
	tassert.CheckFatal(t, err)
	tassert.Fatalf(t, size == 1, "expected GET size 1, got %d", size)
	_, err = io.Copy(io.Discard, warmup)
	tassert.CheckFatal(t, err)
	tassert.CheckFatal(t, warmup.Close())

	r, oah, err := api.GetObjectReaderWithAttrs(bp, bck, "object", &api.GetArgs{Context: ctx})
	tassert.CheckFatal(t, err)
	defer r.Close()
	tassert.Fatalf(t, oah.Size() == 1, "expected GET size 1, got %d", oah.Size())
	tassert.Fatalf(t, oah.RespHeader().Get("Content-Length") == "1", "GET response headers not returned")
	oa := oah.Attrs()
	tassert.Fatalf(t, oa.Version() == "1", "expected GET version 1, got %q", oa.Version())

	cancel()
	select {
	case <-h.canceled:
	case <-time.After(5 * time.Second):
		t.Fatal("GET request context was not canceled")
	}
}

func TestHeadObjectV2Size(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if length := r.URL.Path[strings.LastIndexByte(r.URL.Path, '/')+1:]; length != "missing" {
			w.Header().Set("Content-Length", length)
		}
		w.WriteHeader(http.StatusOK)
		w.(http.Flusher).Flush()
	}))
	defer srv.Close()

	bp := api.BaseParams{Client: srv.Client(), URL: srv.URL}
	bck := cmn.Bck{Name: "bucket", Provider: apc.AIS}
	for _, length := range []string{"missing", "0", "17"} {
		op, err := api.HeadObjectV2(bp, bck, length, apc.GetPropsSize, api.HeadArgs{})
		tassert.CheckFatal(t, err)
		want, _ := strconv.ParseInt(length, 10, 64)
		tassert.Fatalf(t, op.Size == want, "Content-Length %q: got %d, want %d", length, op.Size, want)
	}
}

type resetOnceTransport struct{ calls atomic.Int32 }

func (rt *resetOnceTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if rt.calls.Add(1) == 1 {
		return nil, syscall.ECONNRESET
	}
	if req.Method == http.MethodHead {
		return &http.Response{StatusCode: http.StatusOK, Body: http.NoBody}, nil
	}
	return &http.Response{StatusCode: http.StatusPartialContent, Body: io.NopCloser(strings.NewReader("a")), ContentLength: 1}, nil
}

func TestFirstColdRangeSoftRetry(t *testing.T) {
	ctx := t.Context()
	for _, tc := range []struct {
		name  string
		ctx   context.Context
		calls int
	}{
		{"ordinary", ctx, 2},
		{"no-retry-only", cmn.WithNoRetry(ctx), 2},
		{"first-cold-range", cmn.WithFirstColdRange(ctx), 1},
	} {
		for _, method := range []string{http.MethodGet, http.MethodHead} {
			t.Run(method+"/"+tc.name, func(t *testing.T) {
				rt := &resetOnceTransport{}
				bp := api.BaseParams{Client: &http.Client{Transport: rt}, URL: "http://example.invalid"}
				bck := cmn.Bck{Name: "bucket", Provider: apc.AIS}
				var err error
				if method == http.MethodHead {
					_, err = api.HeadObjectV2Context(tc.ctx, bp, bck, "object", apc.GetPropsSize, api.HeadArgs{})
				} else {
					var r io.ReadCloser
					r, _, err = api.GetObjectReaderWithAttrs(bp, bck, "object", &api.GetArgs{Context: tc.ctx, Header: http.Header{"Range": {"bytes=0-0"}}})
					if r != nil {
						r.Close()
					}
				}
				tassert.Fatalf(t, int(rt.calls.Load()) == tc.calls, "got %d attempts, want %d", rt.calls.Load(), tc.calls)
				if tc.calls == 1 {
					tassert.Fatalf(t, errors.Is(err, syscall.ECONNRESET), "expected connection reset, got %v", err)
				} else {
					tassert.CheckFatal(t, err)
				}
			})
		}
	}
}

func TestHeadObjectV2CancelDuringBackoff(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		rt := &resetOnceTransport{}
		bp := api.BaseParams{URL: "http://ais.invalid", Client: &http.Client{Transport: rt}}
		bck := cmn.Bck{Name: "bucket", Provider: apc.AIS}
		done := make(chan error, 1)
		go func() {
			_, err := api.HeadObjectV2Context(ctx, bp, bck, "object", "", api.HeadArgs{})
			done <- err
		}()

		synctest.Wait() // First attempt failed; the SDK is waiting to retry.
		tassert.Fatalf(t, rt.calls.Load() == 1, "expected one HEAD attempt, got %d", rt.calls.Load())
		start := time.Now()
		cancel()
		err := <-done
		tassert.Fatalf(t, errors.Is(err, context.Canceled), "expected context cancellation, got %v", err)
		tassert.Fatalf(t, time.Since(start) == 0, "HEAD waited %v of virtual time after cancellation", time.Since(start))
		tassert.Fatalf(t, rt.calls.Load() == 1, "unexpected retry after cancellation: %d attempts", rt.calls.Load())
	})
}
