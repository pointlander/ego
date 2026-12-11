// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"math/rand"
	"testing"
)

func TestLMGradient(t *testing.T) {
	cfg := lmConfig{vocab: 5, ctx: 3, d: 4, heads: 2, dff: 6}
	m := newLM(cfg, rand.New(rand.NewSource(1)))
	ex := example{in: []int{1, 2, 0}, tgt: []int{2, 0, 4}}
	ce := m.ce([]example{ex})
	got := append([]float64(nil), m.g...)

	eps := 1e-5
	var worstI int
	var worstDiff, worstNum float64
	for i := range m.p {
		orig := m.p[i]
		m.p[i] = orig + eps
		lp := lmLoss(m, ex)
		m.p[i] = orig - eps
		lm := lmLoss(m, ex)
		m.p[i] = orig
		num := (lp - lm) / (2 * eps)
		diff := math.Abs(num - got[i])
		tol := 1e-6 + 1e-4*math.Abs(num)
		if diff > tol && diff > worstDiff {
			worstDiff = diff
			worstNum = num
			worstI = i
		}
	}
	if worstDiff > 0 {
		t.Fatalf("parameter %d: analytic %.6g numerical %.6g ce %.6g", worstI, got[worstI], worstNum, ce)
	}
}

func TestLMLearnsPattern(t *testing.T) {
	cfg := lmConfig{vocab: 4, ctx: 4, d: 8, heads: 2, dff: 16}
	net := newLM(cfg, rand.New(rand.NewSource(1)))
	opt := newAdam(len(net.p))
	data := []byte{0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3}
	var pos int
	first := net.ce(nextBatch(data, &pos, net.ctx, 4))
	for i := range net.g {
		net.g[i] = 0
	}
	pos = 0
	var last float64
	for range 80 {
		batch := nextBatch(data, &pos, net.ctx, 4)
		for i := range net.g {
			net.g[i] = 0
		}
		last = net.ce(batch)
		opt.stepPlain(net.p, net.g, 1e-2)
	}
	if last >= first*0.7 {
		t.Fatalf("cross-entropy did not fall: start %.4f end %.4f", first, last)
	}
}

func TestJointLearnsPattern(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	ae := newModel(rng)
	cfg := lmConfig{vocab: 4, ctx: 4, d: 8, heads: 2, dff: 16}
	net := newLM(cfg, rng)
	aeOpt := newAdam(len(ae.p))
	lmOpt := newAdam(len(net.p))
	wScale := weightScale(ae, net)
	data := []byte{0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3}
	var pos int
	first, _, _, _ := learn(ae, aeOpt, net, lmOpt, nextBatch(data, &pos, net.ctx, 4), wScale, 1e-3, 1e-2)
	var last float64
	pos = 0
	for range 40 {
		batch := nextBatch(data, &pos, net.ctx, 4)
		var self, w float64
		last, self, w, _ = learn(ae, aeOpt, net, lmOpt, batch, wScale, 1e-3, 1e-2)
		if math.IsNaN(last) || math.IsNaN(self) || math.IsNaN(w) {
			t.Fatal("diverged")
		}
	}
	if last >= first*0.85 {
		t.Fatalf("joint cross-entropy did not fall: start %.4f end %.4f", first, last)
	}
}

func lmLoss(m *lm, ex example) float64 {
	tp := m.forward(ex.in)
	v := m.vocab
	var nll float64
	for i, tgt := range ex.tgt {
		row := tp.logits[i*v : (i+1)*v]
		max := row[0]
		for _, z := range row[1:] {
			if z > max {
				max = z
			}
		}
		var sum float64
		for _, z := range row {
			sum += math.Exp(z - max)
		}
		nll += max + math.Log(sum) - row[tgt]
	}
	return nll / float64(len(ex.tgt))
}
