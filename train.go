// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math/rand"
	"os"
	"strings"
)

// learn runs one joint update on mixed windows and returns the losses.
// Word tokens and weight tokens share one forward, one backward, and one
// clipped parameter step. Word vectors take their own step and return to
// the unit sphere.
func learn(net *lm, opt, vecOpt *adam, batch []example, lr float32, rng *rand.Rand, nNeg int) (nll, mse, rel float32) {
	target := append([]float32(nil), net.p...)
	for i := range net.g {
		net.g[i] = 0
	}
	nll, mse, rel = net.batchLoss(batch, target, true, true, rng, nNeg)
	opt.stepPlain(net.p, net.g, lr)
	vecOpt.stepPlain(net.vecs, net.gVec, lr)
	net.normalizeVecs()
	return nll, mse, rel
}

func loadCorpus(path string) ([]byte, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return []byte(stripGutenberg(string(b))), nil
}

// stripGutenberg drops the Project Gutenberg header and footer when the
// standard markers are present. Text without them is returned unchanged.
func stripGutenberg(s string) string {
	const start = "*** START OF THE PROJECT GUTENBERG EBOOK"
	const end = "*** END OF THE PROJECT GUTENBERG EBOOK"
	if i := strings.Index(s, start); i >= 0 {
		rest := s[i+len(start):]
		if nl := strings.IndexByte(rest, '\n'); nl >= 0 {
			s = rest[nl+1:]
		} else {
			s = rest
		}
	}
	if i := strings.Index(s, end); i >= 0 {
		s = s[:i]
	}
	return s
}

// nextBatch reads n non-overlapping windows of ctx tokens. Each window's
// target is the following token. The cursor wraps to the start of data.
func nextBatch(data []int, pos *int, ctx, n int) []example {
	need := ctx + 1
	if len(data) < need {
		panic("corpus shorter than the context")
	}
	batch := make([]example, n)
	for i := 0; i < n; i++ {
		if *pos+need > len(data) {
			*pos = 0
		}
		in := make([]int, ctx)
		tgt := make([]int, ctx)
		for j := 0; j < ctx; j++ {
			in[j] = data[*pos+j]
			tgt[j] = data[*pos+j+1]
		}
		batch[i] = example{in: in, tgt: tgt}
		*pos += ctx
	}
	return batch
}

// nextMixed reads n windows. Even positions are words and odd positions are
// successive parameters, wrapping at nParam. The text cursor advances by the
// number of words placed. Each word's target is the next text token.
func nextMixed(data []int, textPos, weightPos *int, ctx, n, nParam int) []example {
	nWord := (ctx + 1) / 2
	need := nWord + 1
	if len(data) < need {
		panic("corpus shorter than the context")
	}
	if nParam < 1 {
		panic("parameters")
	}
	batch := make([]example, n)
	for i := 0; i < n; i++ {
		if *textPos+need > len(data) {
			*textPos = 0
		}
		in := make([]int, ctx)
		tgt := make([]int, ctx)
		param := make([]int, ctx)
		wi := 0
		for j := 0; j < ctx; j++ {
			if j%2 == 0 {
				in[j] = data[*textPos+wi]
				tgt[j] = data[*textPos+wi+1]
				param[j] = -1
				wi++
			} else {
				in[j] = -1
				tgt[j] = -1
				param[j] = *weightPos
				*weightPos++
				if *weightPos >= nParam {
					*weightPos = 0
				}
			}
		}
		batch[i] = example{in: in, tgt: tgt, param: param}
		*textPos += nWord
	}
	return batch
}
