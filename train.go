// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math/rand"
	"os"
	"strings"
)

// learn runs one joint update and returns the losses from before each part.
// Reconstruction runs first, on the same path as the language model, with
// the parameter rows in random order. It takes its own clipped step so the
// two losses do not share one clip. The language loss then takes a second
// step. Word vectors take their own step and return to the unit sphere.
func learn(net *lm, opt, vecOpt *adam, batch []example, lr float32, rng *rand.Rand, nNeg int) (nll, mse, rel float32) {
	target := append([]float32(nil), net.p...)
	for i := range net.g {
		net.g[i] = 0
	}
	mse, rel = net.reconstruct(target, parameterRows(len(net.p), net.d, rng))
	opt.stepPlain(net.p, net.g, lr)
	for i := range net.g {
		net.g[i] = 0
	}
	nll = net.nll(batch, rng, nNeg)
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

// parameterRows is the order of width-d rows of a parameter vector.
// A non-nil rng shuffles that order. Every row appears once.
func parameterRows(n, d int, rng *rand.Rand) []int {
	if d < 1 || n < 1 {
		panic("parameter rows")
	}
	nTok := (n + d - 1) / d
	order := make([]int, nTok)
	for i := range order {
		order[i] = i
	}
	if rng != nil {
		rng.Shuffle(nTok, func(i, j int) {
			order[i], order[j] = order[j], order[i]
		})
	}
	return order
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
