// Package backend contains core/backend interface implementations for supported backend providers.
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: MIT
 */
package backend

import (
	"fmt"
	"net/http"
	"strconv"
	"strings"

	"github.com/NVIDIA/aistore/cmn"
	"github.com/NVIDIA/aistore/cmn/cos"
	"github.com/NVIDIA/aistore/core"
)

func responseLength(n *int64) int64 {
	if n == nil {
		return -1
	}
	return *n
}

// Parse the complete length of a 416 response (RFC 9110, section 14.4).
func unsatisfiedSize(resp *http.Response) int64 {
	if resp == nil {
		return -1
	}
	return parseUnsatisfiedSize(resp.Header)
}

func parseUnsatisfiedSize(h http.Header) int64 {
	unit, span, ok := strings.Cut(h.Get("Content-Range"), " */")
	if ok && strings.EqualFold(unit, "bytes") {
		if size, err := strconv.ParseUint(span, 10, 63); err == nil {
			return int64(size)
		}
	}
	return -1
}

func strValue(p *string) string {
	if p == nil {
		return ""
	}
	return *p
}

// Only advertise the contiguous interval actually returned, including a legal EOF clamp.
func httpRangeInfo(status int, header string, size, offset, length int64) *core.RangeReadInfo {
	if status == http.StatusOK {
		return nil // origin served the whole object; use the regular cold fill
	}
	info := &core.RangeReadInfo{}
	unit, spec, _ := strings.Cut(header, " ")
	first, rest, dash := strings.Cut(spec, "-")
	last, n, slash := strings.Cut(rest, "/")
	start, e1 := strconv.ParseUint(first, 10, 63)
	end, e2 := strconv.ParseUint(last, 10, 63)
	total, e3 := strconv.ParseUint(n, 10, 63)
	if status != http.StatusPartialContent || !strings.EqualFold(unit, "bytes") || !dash || !slash || e1 != nil || e2 != nil || e3 != nil ||
		offset < 0 || length <= 0 || int64(start) != offset || end < start || end >= total ||
		int64(end-start+1) != min(length, int64(total)-offset) || (size != cos.ContentLengthUnknown && size != int64(end-start+1)) {
		info.Err = fmt.Errorf("invalid range response: status %d, Content-Range %q, body %d for offset %d length %d", status, header, size, offset, length)
		return info
	}
	info.Attrs.Size = int64(total)
	return info
}

func rangeETag(tag string, allowBare bool) string {
	if len(tag) >= 2 && tag[0] == '"' && tag[len(tag)-1] == '"' {
		tag = tag[1 : len(tag)-1]
	} else if !allowBare || strings.HasPrefix(tag, "W/") {
		return ""
	}
	for i := range len(tag) {
		if tag[i] < 0x21 || tag[i] == '"' || tag[i] == 0x7f {
			return ""
		}
	}
	return tag
}

func setRangeAttrs(res *core.GetReaderResult, provider, contentType, version, etag string) {
	oa := &res.Range.Attrs
	oa.SetCustomKey(cmn.SourceObjMD, provider)
	if contentType != "" {
		oa.SetContentType(contentType)
	}
	if version != "" {
		oa.SetVersion(version)
		oa.SetCustomKey(cmn.VersionObjMD, version)
	}
	if etag != "" {
		oa.SetCustomKey(cmn.ETag, etag)
	}
}
