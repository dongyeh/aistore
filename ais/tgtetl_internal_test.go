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
