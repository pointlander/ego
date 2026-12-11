// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"os"
	"strings"
)

// learn runs one joint update and returns the losses from before it.
// The autoencoder takes its self-reconstruction step first. A second step
// reconstructs the language-model weights and applies the language-model
// cross-entropy. Splitting the steps keeps the self-reconstruction gradient
// intact when it is clipped.
func learn(ae *model, aeOpt *adam, net *lm, lmOpt *adam, batch []example, wScale, aeLR, lmLR float64) (ce, selfMSE, weightMSE, weightRel float64) {
	selfMSE = ae.backward(ae.forward())
	aeOpt.step(ae, aeLR)
	for i := range ae.g {
		ae.g[i] = 0
	}
	for i := range net.g {
		net.g[i] = 0
	}
	weightMSE, weightRel = ae.encodeAll(net.p, net.g, wScale)
	ce = net.ce(batch)
	aeOpt.step(ae, aeLR)
	lmOpt.stepPlain(net.p, net.g, lmLR)
	return ce, selfMSE, weightMSE, weightRel
}

// weightScale balances the autoencoder's two reconstruction gradients.
// The language model has many more parameters than the autoencoder, so an
// unscaled reconstruction would swamp the self-reconstruction term.
func weightScale(ae *model, net *lm) float64 {
	_ = ae.backward(ae.forward())
	selfNorm := math.Sqrt(dot(ae.g, ae.g))
	for i := range ae.g {
		ae.g[i] = 0
	}
	for i := range net.g {
		net.g[i] = 0
	}
	_, _ = ae.encodeAll(net.p, net.g, 1)
	lmNorm := math.Sqrt(dot(ae.g, ae.g))
	for i := range ae.g {
		ae.g[i] = 0
	}
	for i := range net.g {
		net.g[i] = 0
	}
	if lmNorm == 0 {
		return 1
	}
	return selfNorm / lmNorm
}

func dot(a, b []float64) float64 {
	var s float64
	for i := range a {
		s += a[i] * b[i]
	}
	return s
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

// nextBatch reads n non-overlapping windows of ctx bytes. Each window's
// target is the following byte. The cursor wraps to the start of data.
func nextBatch(data []byte, pos *int, ctx, n int) []example {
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
			in[j] = int(data[*pos+j])
			tgt[j] = int(data[*pos+j+1])
		}
		batch[i] = example{in: in, tgt: tgt}
		*pos += ctx
	}
	return batch
}
