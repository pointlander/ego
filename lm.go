// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"math/rand"
	"sort"
)

// vecWidth is the width of each word vector in the Shakespeare model.
const vecWidth = 64

// lmConfig is a pre-norm causal transformer.
// Each block is layer norm, causal self-attention, a residual, layer norm,
// a feed-forward layer, and a residual. A final layer norm and a map back
// to the word-vector width follow the stack.
type lmConfig struct {
	words, ctx, d, heads, dff, layers int
}

func shakespeareConfig(words int) lmConfig {
	return lmConfig{words: words, ctx: 64, d: vecWidth, heads: 4, dff: 256, layers: 2}
}

// lm is a word-vector transformer language model.
// Each word is a unit vector of width d. The network reads those vectors
// and scores the next word by a dot product with its vector. There is no
// vocabulary-sized matrix. The transformer weights are autoencoded. The
// word vectors are trained with the language loss and kept on the unit sphere.
type lm struct {
	words, ctx, d, heads, dff int
	p, g                      []float64
	vecs, gVec                []float64
	layers                    []block

	pos        int
	lnfw, lnfb int
	out        int
}

type block struct {
	ln1w, ln1b     int
	wq, wk, wv, wo int
	bq, bk, bv, bo int
	ln2w, ln2b     int
	w1, b1, w2, b2 int
}

func newLM(cfg lmConfig, vecs []float64, rng *rand.Rand) *lm {
	if cfg.words < 1 || cfg.ctx < 1 || cfg.d < 1 || cfg.heads < 1 || cfg.d%cfg.heads != 0 || cfg.dff < 1 || cfg.layers < 1 {
		panic("lm config")
	}
	if len(vecs) != cfg.words*cfg.d {
		panic("word vectors")
	}
	d, ctx, dff := cfg.d, cfg.ctx, cfg.dff
	per := 2*d + 4*d*d + 4*d + 2*d + d*dff + dff + dff*d + d
	n := ctx*d + cfg.layers*per + 2*d + d*d
	m := &lm{
		words: cfg.words, ctx: ctx, d: d, heads: cfg.heads, dff: dff,
		p:    make([]float64, n),
		g:    make([]float64, n),
		vecs: vecs,
		gVec: make([]float64, len(vecs)),
	}
	o := 0
	take := func(size int) int {
		at := o
		o += size
		return at
	}
	m.pos = take(ctx * d)
	m.layers = make([]block, cfg.layers)
	for i := range m.layers {
		m.layers[i] = block{
			ln1w: take(d), ln1b: take(d),
			wq: take(d * d), wk: take(d * d), wv: take(d * d), wo: take(d * d),
			bq: take(d), bk: take(d), bv: take(d), bo: take(d),
			ln2w: take(d), ln2b: take(d),
			w1: take(d * dff), b1: take(dff),
			w2: take(dff * d), b2: take(d),
		}
	}
	m.lnfw = take(d)
	m.lnfb = take(d)
	m.out = take(d * d)
	if o != n {
		panic("lm parameter layout does not match the count")
	}
	const std = 0.02
	initLM(rng, m.p[m.pos:m.pos+ctx*d], std)
	initLM(rng, m.p[m.out:m.out+d*d], std)
	for _, layer := range m.layers {
		initLM(rng, m.p[layer.wq:layer.wq+d*d], std)
		initLM(rng, m.p[layer.wk:layer.wk+d*d], std)
		initLM(rng, m.p[layer.wv:layer.wv+d*d], std)
		initLM(rng, m.p[layer.wo:layer.wo+d*d], std)
		initLM(rng, m.p[layer.w1:layer.w1+d*dff], std)
		initLM(rng, m.p[layer.w2:layer.w2+dff*d], std)
		for _, off := range []int{layer.ln1w, layer.ln2w} {
			for j := 0; j < d; j++ {
				m.p[off+j] = 1
			}
		}
	}
	for j := 0; j < d; j++ {
		m.p[m.lnfw+j] = 1
	}
	return m
}

func initLM(rng *rand.Rand, w []float64, std float64) {
	for i := range w {
		w[i] = rng.NormFloat64() * std
	}
}

func (m *lm) w(off, n int) []float64  { return m.p[off : off+n] }
func (m *lm) dw(off, n int) []float64 { return m.g[off : off+n] }

type example struct {
	in, tgt []int
}

type blockTape struct {
	ln1, ln2 lnTape
	mha      mhaTape
	ffn      ffnTape
	r1       []float64
}

type lmTape struct {
	ids    []int
	blocks []blockTape
	lnf    lnTape
	pred   []float64
}

// forward runs one window. len(ids) is at most the context length.
func (m *lm) forward(ids []int) lmTape {
	t := len(ids)
	if t == 0 || t > m.ctx {
		panic("context length")
	}
	d := m.d
	h := m.embed(ids)
	blocks := make([]blockTape, len(m.layers))
	for li, layer := range m.layers {
		n1 := lnForward(h, m.w(layer.ln1w, d), m.w(layer.ln1b, d), t, d)
		ay, attn := mhaForward(n1.y,
			m.w(layer.wq, d*d), m.w(layer.wk, d*d), m.w(layer.wv, d*d), m.w(layer.wo, d*d),
			m.w(layer.bq, d), m.w(layer.bk, d), m.w(layer.bv, d), m.w(layer.bo, d),
			t, d, m.heads)
		r1 := addVec(h, ay)
		n2 := lnForward(r1, m.w(layer.ln2w, d), m.w(layer.ln2b, d), t, d)
		fy, ffn := ffnForward(n2.y, m.w(layer.w1, d*m.dff), m.w(layer.w2, m.dff*d), m.w(layer.b1, m.dff), m.w(layer.b2, d), t, d, m.dff)
		h = addVec(r1, fy)
		blocks[li] = blockTape{ln1: n1, ln2: n2, mha: attn, ffn: ffn, r1: r1}
	}
	nf := lnForward(h, m.w(m.lnfw, d), m.w(m.lnfb, d), t, d)
	pred := mul(nf.y, m.w(m.out, d*d), t, d, d)
	return lmTape{ids: append([]int(nil), ids...), blocks: blocks, lnf: nf, pred: pred}
}

func (m *lm) embed(ids []int) []float64 {
	t, d := len(ids), m.d
	x := make([]float64, t*d)
	pos := m.w(m.pos, m.ctx*d)
	for i, id := range ids {
		if id < 0 || id >= m.words {
			panic("token id")
		}
		base := id * d
		for j := 0; j < d; j++ {
			x[i*d+j] = m.vecs[base+j] + pos[i*d+j]
		}
	}
	return x
}

// backward accumulates the gradient of the mean next-word loss.
// Each position scores the target word and either every word or nNeg other
// words. nNeg <= 0 scores the whole lexicon. inv is 1 over the batch tokens.
// The returned value is the sum of token losses. Word-vector gradients
// accumulate into m.gVec, which this function does not clear.
func (m *lm) backward(tp lmTape, tgt []int, inv float64, rng *rand.Rand, nNeg int) float64 {
	t, d := len(tp.ids), m.d
	if len(tgt) != t {
		panic("target length")
	}
	scale := math.Sqrt(float64(d))
	dPred := make([]float64, t*d)
	var nll float64
	for i := 0; i < t; i++ {
		pred := tp.pred[i*d : (i+1)*d]
		classes := m.classes(tgt[i], rng, nNeg)
		nll += m.scoreGrad(pred, dPred[i*d:(i+1)*d], tgt[i], classes, scale, inv)
	}

	dNf := make([]float64, t*d)
	mulBackward(tp.lnf.y, m.w(m.out, d*d), dPred, t, d, d, dNf, m.dw(m.out, d*d))
	dH := lnBackward(tp.lnf, m.w(m.lnfw, d), m.dw(m.lnfw, d), m.dw(m.lnfb, d), dNf)
	for li := len(m.layers) - 1; li >= 0; li-- {
		dH = m.backwardBlock(m.layers[li], tp.blocks[li], dH)
	}

	gPos := m.dw(m.pos, m.ctx*d)
	for i := 0; i < t; i++ {
		id := tp.ids[i]
		base := id * d
		for j := 0; j < d; j++ {
			g := dH[i*d+j]
			gPos[i*d+j] += g
			m.gVec[base+j] += g
		}
	}
	return nll
}

// classes is the target followed by other word ids. nNeg <= 0, or a request
// for every other word, returns the whole lexicon.
func (m *lm) classes(tgt int, rng *rand.Rand, nNeg int) []int {
	if tgt < 0 || tgt >= m.words {
		panic("token id")
	}
	if nNeg <= 0 || nNeg >= m.words-1 {
		ids := make([]int, m.words)
		for i := range ids {
			ids[i] = i
		}
		return ids
	}
	if rng == nil {
		panic("missing rng")
	}
	ids := make([]int, 1, nNeg+1)
	ids[0] = tgt
	for len(ids) < nNeg+1 {
		id := rng.Intn(m.words)
		dup := false
		for _, have := range ids {
			if have == id {
				dup = true
				break
			}
		}
		if !dup {
			ids = append(ids, id)
		}
	}
	return ids
}

// scoreGrad writes the gradient of one token's log loss. classes contains tgt.
func (m *lm) scoreGrad(pred, dPred []float64, tgt int, classes []int, scale, inv float64) float64 {
	d := m.d
	scores := make([]float64, len(classes))
	max := math.Inf(-1)
	tIndex := -1
	for k, id := range classes {
		if id == tgt {
			tIndex = k
		}
		base := id * d
		var s float64
		for j := 0; j < d; j++ {
			s += pred[j] * m.vecs[base+j]
		}
		s *= scale
		scores[k] = s
		if s > max {
			max = s
		}
	}
	if tIndex < 0 {
		panic("target not scored")
	}
	tgtScore := scores[tIndex]
	var sum float64
	for k, s := range scores {
		e := math.Exp(s - max)
		scores[k] = e
		sum += e
	}
	invSum := 1 / sum
	for k, id := range classes {
		ds := scores[k] * invSum
		if k == tIndex {
			ds -= 1
		}
		ds *= inv * scale
		base := id * d
		for j := 0; j < d; j++ {
			dPred[j] += ds * m.vecs[base+j]
			m.gVec[base+j] += ds * pred[j]
		}
	}
	return max + math.Log(sum) - tgtScore
}

// normalizeVecs puts every word vector back on the unit sphere.
func (m *lm) normalizeVecs() {
	d := m.d
	for i := 0; i < m.words; i++ {
		row := m.vecs[i*d : (i+1)*d]
		var sum float64
		for _, v := range row {
			sum += v * v
		}
		if sum == 0 {
			continue
		}
		inv := 1 / math.Sqrt(sum)
		for j := range row {
			row[j] *= inv
		}
	}
}

func (m *lm) backwardBlock(layer block, tp blockTape, dH []float64) []float64 {
	d := m.d
	dN2 := ffnBackward(tp.ffn,
		m.w(layer.w1, d*m.dff), m.w(layer.w2, m.dff*d),
		m.dw(layer.w1, d*m.dff), m.dw(layer.w2, m.dff*d),
		m.dw(layer.b1, m.dff), m.dw(layer.b2, d), dH)
	dR1Skip := lnBackward(tp.ln2, m.w(layer.ln2w, d), m.dw(layer.ln2w, d), m.dw(layer.ln2b, d), dN2)
	dR1 := make([]float64, len(dH))
	for i := range dR1 {
		dR1[i] = dH[i] + dR1Skip[i]
	}
	dN1 := mhaBackward(tp.mha,
		m.w(layer.wq, d*d), m.w(layer.wk, d*d), m.w(layer.wv, d*d), m.w(layer.wo, d*d),
		m.dw(layer.wq, d*d), m.dw(layer.wk, d*d), m.dw(layer.wv, d*d), m.dw(layer.wo, d*d),
		m.dw(layer.bq, d), m.dw(layer.bk, d), m.dw(layer.bv, d), m.dw(layer.bo, d), dR1)
	dIn := lnBackward(tp.ln1, m.w(layer.ln1w, d), m.dw(layer.ln1w, d), m.dw(layer.ln1b, d), dN1)
	for i := range dIn {
		dIn[i] += dR1[i]
	}
	return dIn
}

// nll is the mean next-word loss. nNeg <= 0 scores every word vector.
// Transformer gradients accumulate into m.g. Word-vector gradients replace m.gVec.
func (m *lm) nll(batch []example, rng *rand.Rand, nNeg int) float64 {
	for i := range m.gVec {
		m.gVec[i] = 0
	}
	n := 0
	for _, ex := range batch {
		n += len(ex.in)
	}
	if n == 0 {
		return 0
	}
	inv := 1 / float64(n)
	var sum float64
	for _, ex := range batch {
		tp := m.forward(ex.in)
		sum += m.backward(tp, ex.tgt, inv, rng, nNeg)
	}
	return sum / float64(n)
}

// sample continues prompt by n tokens. Each step predicts a vector and
// picks a word near it. temp scales the similarities. topK keeps only the
// nearest words; zero or a topK at least as wide as the lexicon keeps every word.
func (m *lm) sample(rng *rand.Rand, prompt []int, n int, temp float64, topK int) []int {
	if temp <= 0 {
		temp = 1
	}
	ids := append([]int(nil), prompt...)
	if len(ids) == 0 {
		ids = []int{0}
	}
	scores := make([]float64, m.words)
	for range n {
		window := ids
		if len(window) > m.ctx {
			window = window[len(window)-m.ctx:]
		}
		tp := m.forward(window)
		pred := tp.pred[(len(window)-1)*m.d : len(window)*m.d]
		scale := math.Sqrt(float64(m.d))
		for i := 0; i < m.words; i++ {
			base := i * m.d
			var s float64
			for j := 0; j < m.d; j++ {
				s += pred[j] * m.vecs[base+j]
			}
			scores[i] = s * scale
		}
		ids = append(ids, sampleRow(rng, scores, temp, topK))
	}
	return ids
}

func sampleRow(rng *rand.Rand, logits []float64, temp float64, topK int) int {
	row := make([]float64, len(logits))
	for i, v := range logits {
		row[i] = v / temp
	}
	if topK > 0 && topK < len(row) {
		order := append([]float64(nil), row...)
		sort.Float64s(order)
		thresh := order[len(order)-topK]
		for i, v := range row {
			if v < thresh {
				row[i] = math.Inf(-1)
			}
		}
	}
	max := math.Inf(-1)
	for _, v := range row {
		if v > max {
			max = v
		}
	}
	var sum float64
	probs := make([]float64, len(row))
	for i, v := range row {
		if math.IsInf(v, -1) {
			continue
		}
		probs[i] = math.Exp(v - max)
		sum += probs[i]
	}
	r := rng.Float64() * sum
	var acc float64
	for i, p := range probs {
		acc += p
		if r <= acc {
			return i
		}
	}
	return len(row) - 1
}

func addVec(a, b []float64) []float64 {
	out := make([]float64, len(a))
	for i := range a {
		out[i] = a[i] + b[i]
	}
	return out
}

func addBias(y, b []float64, t, d int) {
	for i := 0; i < t; i++ {
		for j := 0; j < d; j++ {
			y[i*d+j] += b[j]
		}
	}
}

func accBias(g, dy []float64, t, d int) {
	for i := 0; i < t; i++ {
		for j := 0; j < d; j++ {
			g[j] += dy[i*d+j]
		}
	}
}

const lnEps = 1e-5

type lnTape struct {
	y, xhat    []float64
	mean, rstd []float64
	t, d       int
}

func lnForward(x, w, b []float64, t, d int) lnTape {
	xhat := make([]float64, t*d)
	mean := make([]float64, t)
	rstd := make([]float64, t)
	y := make([]float64, t*d)
	invD := 1 / float64(d)
	for i := 0; i < t; i++ {
		var sum float64
		for j := 0; j < d; j++ {
			sum += x[i*d+j]
		}
		mu := sum * invD
		var varr float64
		for j := 0; j < d; j++ {
			dl := x[i*d+j] - mu
			varr += dl * dl
		}
		varr *= invD
		rs := 1 / math.Sqrt(varr+lnEps)
		mean[i] = mu
		rstd[i] = rs
		for j := 0; j < d; j++ {
			xh := (x[i*d+j] - mu) * rs
			xhat[i*d+j] = xh
			y[i*d+j] = xh*w[j] + b[j]
		}
	}
	return lnTape{y: y, xhat: xhat, mean: mean, rstd: rstd, t: t, d: d}
}

func lnBackward(tp lnTape, w, gw, gb, dy []float64) []float64 {
	t, d := tp.t, tp.d
	dx := make([]float64, t*d)
	invD := 1 / float64(d)
	for i := 0; i < t; i++ {
		rs := tp.rstd[i]
		var sumDy, sumDyXhat float64
		for j := 0; j < d; j++ {
			dxh := dy[i*d+j] * w[j]
			dx[i*d+j] = dxh
			sumDy += dxh
			sumDyXhat += dxh * tp.xhat[i*d+j]
			gw[j] += dy[i*d+j] * tp.xhat[i*d+j]
			gb[j] += dy[i*d+j]
		}
		sumDy *= invD
		sumDyXhat *= invD
		for j := 0; j < d; j++ {
			dx[i*d+j] = rs * (dx[i*d+j] - sumDy - tp.xhat[i*d+j]*sumDyXhat)
		}
	}
	return dx
}

type mhaTape struct {
	x, q, k, v  []float64
	attn, ctx   []float64
	t, d, h, dh int
}

func mhaForward(x, wq, wk, wv, wo, bq, bk, bv, bo []float64, t, d, h int) ([]float64, mhaTape) {
	dh := d / h
	q := mul(x, wq, t, d, d)
	k := mul(x, wk, t, d, d)
	v := mul(x, wv, t, d, d)
	addBias(q, bq, t, d)
	addBias(k, bk, t, d)
	addBias(v, bv, t, d)
	scale := 1 / math.Sqrt(float64(dh))
	attn := make([]float64, h*t*t)
	ctx := make([]float64, t*d)
	scores := make([]float64, t)
	for head := 0; head < h; head++ {
		for i := 0; i < t; i++ {
			max := math.Inf(-1)
			for j := 0; j <= i; j++ {
				var dot float64
				for c := 0; c < dh; c++ {
					dot += q[i*d+head*dh+c] * k[j*d+head*dh+c]
				}
				s := dot * scale
				scores[j] = s
				if s > max {
					max = s
				}
			}
			var sum float64
			base := (head*t + i) * t
			for j := 0; j <= i; j++ {
				e := math.Exp(scores[j] - max)
				attn[base+j] = e
				sum += e
			}
			inv := 1 / sum
			for j := 0; j <= i; j++ {
				attn[base+j] *= inv
			}
			for c := 0; c < dh; c++ {
				var s float64
				for j := 0; j <= i; j++ {
					s += attn[base+j] * v[j*d+head*dh+c]
				}
				ctx[i*d+head*dh+c] = s
			}
		}
	}
	y := mul(ctx, wo, t, d, d)
	addBias(y, bo, t, d)
	return y, mhaTape{x: x, q: q, k: k, v: v, attn: attn, ctx: ctx, t: t, d: d, h: h, dh: dh}
}

func mhaBackward(tp mhaTape, wq, wk, wv, wo, gq, gk, gv, gwo, gbq, gbk, gbv, gbo, dy []float64) []float64 {
	t, d, h, dh := tp.t, tp.d, tp.h, tp.dh
	dCtx := make([]float64, t*d)
	mulBackward(tp.ctx, wo, dy, t, d, d, dCtx, gwo)
	accBias(gbo, dy, t, d)

	dAttn := make([]float64, h*t*t)
	dV := make([]float64, t*d)
	for head := 0; head < h; head++ {
		for i := 0; i < t; i++ {
			base := (head*t + i) * t
			for j := 0; j <= i; j++ {
				var s float64
				for c := 0; c < dh; c++ {
					s += dCtx[i*d+head*dh+c] * tp.v[j*d+head*dh+c]
				}
				dAttn[base+j] = s
			}
			for j := 0; j <= i; j++ {
				for c := 0; c < dh; c++ {
					dV[j*d+head*dh+c] += tp.attn[base+j] * dCtx[i*d+head*dh+c]
				}
			}
		}
	}

	scale := 1 / math.Sqrt(float64(dh))
	dQ := make([]float64, t*d)
	dK := make([]float64, t*d)
	for head := 0; head < h; head++ {
		for i := 0; i < t; i++ {
			base := (head*t + i) * t
			var dot float64
			for j := 0; j <= i; j++ {
				dot += tp.attn[base+j] * dAttn[base+j]
			}
			for j := 0; j <= i; j++ {
				dS := tp.attn[base+j] * (dAttn[base+j] - dot) * scale
				for c := 0; c < dh; c++ {
					dQ[i*d+head*dh+c] += dS * tp.k[j*d+head*dh+c]
					dK[j*d+head*dh+c] += dS * tp.q[i*d+head*dh+c]
				}
			}
		}
	}

	dx := make([]float64, t*d)
	mulBackward(tp.x, wq, dQ, t, d, d, dx, gq)
	mulBackward(tp.x, wk, dK, t, d, d, dx, gk)
	mulBackward(tp.x, wv, dV, t, d, d, dx, gv)
	accBias(gbq, dQ, t, d)
	accBias(gbk, dK, t, d)
	accBias(gbv, dV, t, d)
	return dx
}

type ffnTape struct {
	x, z, h   []float64
	t, d, dff int
}

func ffnForward(x, w1, w2, b1, b2 []float64, t, d, dff int) ([]float64, ffnTape) {
	z := mul(x, w1, t, d, dff)
	addBias(z, b1, t, dff)
	h := make([]float64, len(z))
	for i, v := range z {
		h[i] = gelu(v)
	}
	y := mul(h, w2, t, dff, d)
	addBias(y, b2, t, d)
	return y, ffnTape{x: x, z: z, h: h, t: t, d: d, dff: dff}
}

func ffnBackward(tp ffnTape, w1, w2, gw1, gw2, gb1, gb2, dy []float64) []float64 {
	dh := make([]float64, tp.t*tp.dff)
	mulBackward(tp.h, w2, dy, tp.t, tp.dff, tp.d, dh, gw2)
	accBias(gb2, dy, tp.t, tp.d)
	dz := make([]float64, len(dh))
	for i, v := range dh {
		dz[i] = v * geluPrime(tp.z[i])
	}
	dx := make([]float64, tp.t*tp.d)
	mulBackward(tp.x, w1, dz, tp.t, tp.d, tp.dff, dx, gw1)
	accBias(gb1, dz, tp.t, tp.dff)
	return dx
}
