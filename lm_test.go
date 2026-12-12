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
	cfg := lmConfig{words: 5, ctx: 3, d: 4, heads: 2, dff: 6, layers: 2}
	m := newLM(cfg, unitVecs(5, 4, 2), rand.New(rand.NewSource(1)))
	ex := example{in: []int{1, 2, 0}, tgt: []int{2, 0, 4}}
	nll := m.nll([]example{ex}, nil, 0)
	gotP := append([]float32(nil), m.g...)
	gotV := append([]float32(nil), m.gVec...)
	checkGrad(t, "parameter", m.p, gotP, func() float32 { return lmLoss(m, ex) })
	checkGrad(t, "vector", m.vecs, gotV, func() float32 { return lmLoss(m, ex) })
	if nll < 0 {
		t.Fatalf("loss %.6g", nll)
	}
}

func checkGrad(t *testing.T, name string, p, g []float32, loss func() float32) {
	t.Helper()
	// A step of 1e-5 drowns in float32 roundoff. 1e-3 leaves about 2e-4 of noise.
	eps := float32(1e-3)
	var worstI int
	var worstDiff, worstNum, worstAn float32
	for i := range p {
		orig := p[i]
		p[i] = orig + eps
		lp := loss()
		p[i] = orig - eps
		lm := loss()
		p[i] = orig
		num := (lp - lm) / (2 * eps)
		diff := float32(math.Abs(float64(num - g[i])))
		tol := 4e-4 + 1e-2*float32(math.Abs(float64(num)))
		if diff > tol && diff > worstDiff {
			worstDiff = diff
			worstNum = num
			worstAn = g[i]
			worstI = i
		}
	}
	if worstDiff > 0 {
		t.Fatalf("%s %d: analytic %.6g numerical %.6g", name, worstI, worstAn, worstNum)
	}
}

func TestLMLearnsPattern(t *testing.T) {
	cfg := lmConfig{words: 4, ctx: 4, d: 8, heads: 2, dff: 16, layers: 2}
	net := newLM(cfg, unitVecs(4, 8, 2), rand.New(rand.NewSource(1)))
	opt := newAdam(len(net.p))
	vecOpt := newAdam(len(net.vecs))
	data := []int{0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3}
	var pos int
	first := net.nll(nextBatch(data, &pos, net.ctx, 4), nil, 0)
	for i := range net.g {
		net.g[i] = 0
	}
	pos = 0
	var last float32
	for range 80 {
		batch := nextBatch(data, &pos, net.ctx, 4)
		for i := range net.g {
			net.g[i] = 0
		}
		last = net.nll(batch, nil, 0)
		opt.stepPlain(net.p, net.g, 1e-2)
		vecOpt.stepPlain(net.vecs, net.gVec, 1e-2)
		net.normalizeVecs()
	}
	if last >= first*0.7 {
		t.Fatalf("word-vector loss did not fall: start %.4f end %.4f", first, last)
	}
}

func TestJointLearnsPattern(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	ae := newModel(rng)
	cfg := lmConfig{words: 4, ctx: 4, d: 8, heads: 2, dff: 16, layers: 2}
	net := newLM(cfg, unitVecs(4, 8, 2), rng)
	aeOpt := newAdam(len(ae.p))
	lmOpt := newAdam(len(net.p))
	vecOpt := newAdam(len(net.vecs))
	wScale := weightScale(ae, net)
	data := []int{0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3}
	var pos int
	first, _, _, _ := learn(ae, aeOpt, net, lmOpt, vecOpt, nextBatch(data, &pos, net.ctx, 4), wScale, 1e-3, 1e-2, rng, 0)
	var last float32
	pos = 0
	for range 40 {
		batch := nextBatch(data, &pos, net.ctx, 4)
		var self, w float32
		last, self, w, _ = learn(ae, aeOpt, net, lmOpt, vecOpt, batch, wScale, 1e-3, 1e-2, rng, 0)
		if math.IsNaN(float64(last)) || math.IsNaN(float64(self)) || math.IsNaN(float64(w)) {
			t.Fatal("diverged")
		}
	}
	if last >= first*0.85 {
		t.Fatalf("joint word-vector loss did not fall: start %.4f end %.4f", first, last)
	}
}

func TestTopK(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	logits := []float32{0, 0, 0, 5, 0}
	for range 20 {
		if sampleRow(rng, logits, 0.8, 1) != 3 {
			t.Fatal("top-1 did not keep the largest logit")
		}
	}
}

func TestTokenizeRoundTrip(t *testing.T) {
	in := "To be, or not to be\ndon't"
	pieces := tokenize(in)
	want := []string{"To", "be", ",", "or", "not", "to", "be", "\n", "don't"}
	if len(pieces) != len(want) {
		t.Fatalf("tokens %q", pieces)
	}
	for i := range want {
		if pieces[i] != want[i] {
			t.Fatalf("token %d: got %q want %q", i, pieces[i], want[i])
		}
	}
	lex := buildVocab(pieces, 16, 64)
	got := lex.text(lex.encode(pieces))
	if got != "To be, or not to be\ndon't" {
		t.Fatalf("round trip %q", got)
	}
}

func TestWordVectors(t *testing.T) {
	a := make([]float32, vecWidth)
	b := make([]float32, vecWidth)
	wordVector("king", a)
	wordVector("king", b)
	for i := range a {
		if a[i] != b[i] {
			t.Fatal("word vector is not deterministic")
		}
	}
	var norm float32
	for _, v := range a {
		norm += v * v
	}
	// The squared norm of a float32 unit vector is off by about one ulp.
	if math.Abs(float64(norm-1)) > 1e-6 {
		t.Fatalf("norm %.10g err %.10g", norm, norm-1)
	}
	wordVector("kings", b)
	var same int
	for i := range a {
		if a[i] == b[i] {
			same++
		}
	}
	if same == len(a) {
		t.Fatal("different words share a vector")
	}
	lex := buildVocab([]string{"king", "kings", "\n", "king"}, 0, vecWidth)
	if len(lex.tok) != 3 || len(lex.vec) != 3*vecWidth {
		t.Fatalf("lexicon %d", len(lex.tok))
	}
	var self float32
	base := lex.id["king"] * vecWidth
	for j := 0; j < vecWidth; j++ {
		self += lex.vec[base+j] * lex.vec[base+j]
	}
	for _, other := range []string{"kings", "\n"} {
		var dot float32
		ob := lex.id[other] * vecWidth
		for j := 0; j < vecWidth; j++ {
			dot += lex.vec[base+j] * lex.vec[ob+j]
		}
		if dot >= self {
			t.Fatalf("%s is nearer than king", other)
		}
	}
}

func lmLoss(m *lm, ex example) float32 {
	tp := m.forward(ex.in)
	d := m.d
	scale := fsqrt(float32(d))
	var nll float32
	for i, tgt := range ex.tgt {
		pred := tp.pred[i*d : (i+1)*d]
		max := finf()
		scores := make([]float32, m.words)
		for w := 0; w < m.words; w++ {
			base := w * d
			s := dot32(pred, m.vecs[base:base+d]) * scale
			scores[w] = s
			if s > max {
				max = s
			}
		}
		var sum float32
		for _, s := range scores {
			sum += fexp(s - max)
		}
		nll += max + flog(sum) - scores[tgt]
	}
	return nll / float32(len(ex.tgt))
}

func unitVecs(words, d int, seed int64) []float32 {
	rng := rand.New(rand.NewSource(seed))
	v := make([]float32, words*d)
	for w := 0; w < words; w++ {
		row := v[w*d : (w+1)*d]
		var sum float32
		for j := range row {
			row[j] = float32(rng.NormFloat64())
			sum += row[j] * row[j]
		}
		inv := 1 / fsqrt(sum)
		for j := range row {
			row[j] *= inv
		}
	}
	return v
}
