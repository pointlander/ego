// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"math/rand"
)

// lmConfig is one pre-norm causal transformer block.
// Tokens are bytes. The block is token embedding, position embedding,
// layer norm, causal self-attention, a residual, layer norm, a feed-forward
// layer, a residual, layer norm, and a vocabulary projection.
type lmConfig struct {
	vocab, ctx, d, heads, dff int
}

func shakespeareConfig() lmConfig {
	return lmConfig{vocab: 256, ctx: 32, d: 32, heads: 4, dff: 64}
}

// lm is a byte-level transformer language model.
// Its parameter vector is autoencoded by the weight autoencoder.
type lm struct {
	vocab, ctx, d, heads, dff int
	p, g                      []float64

	emb, pos       int
	ln1w, ln1b     int
	wq, wk, wv, wo int
	bq, bk, bv, bo int
	ln2w, ln2b     int
	w1, b1, w2, b2 int
	lnfw, lnfb     int
	wh, bh         int
}

func newLM(cfg lmConfig, rng *rand.Rand) *lm {
	if cfg.vocab < 2 || cfg.ctx < 1 || cfg.d < 1 || cfg.heads < 1 || cfg.d%cfg.heads != 0 || cfg.dff < 1 {
		panic("lm config")
	}
	d, v, ctx, dff := cfg.d, cfg.vocab, cfg.ctx, cfg.dff
	n := v*d + ctx*d +
		2*d +
		4*d*d + 4*d +
		2*d +
		d*dff + dff + dff*d + d +
		2*d +
		d*v + v
	m := &lm{
		vocab: v, ctx: ctx, d: d, heads: cfg.heads, dff: dff,
		p: make([]float64, n),
		g: make([]float64, n),
	}
	o := 0
	take := func(size int) int {
		at := o
		o += size
		return at
	}
	m.emb = take(v * d)
	m.pos = take(ctx * d)
	m.ln1w = take(d)
	m.ln1b = take(d)
	m.wq = take(d * d)
	m.wk = take(d * d)
	m.wv = take(d * d)
	m.wo = take(d * d)
	m.bq = take(d)
	m.bk = take(d)
	m.bv = take(d)
	m.bo = take(d)
	m.ln2w = take(d)
	m.ln2b = take(d)
	m.w1 = take(d * dff)
	m.b1 = take(dff)
	m.w2 = take(dff * d)
	m.b2 = take(d)
	m.lnfw = take(d)
	m.lnfb = take(d)
	m.wh = take(d * v)
	m.bh = take(v)
	if o != n {
		panic("lm parameter layout does not match the count")
	}
	const std = 0.02
	initLM(rng, m.p[m.emb:m.emb+v*d], std)
	initLM(rng, m.p[m.pos:m.pos+ctx*d], std)
	initLM(rng, m.p[m.wq:m.wq+d*d], std)
	initLM(rng, m.p[m.wk:m.wk+d*d], std)
	initLM(rng, m.p[m.wv:m.wv+d*d], std)
	initLM(rng, m.p[m.wo:m.wo+d*d], std)
	initLM(rng, m.p[m.w1:m.w1+d*dff], std)
	initLM(rng, m.p[m.w2:m.w2+dff*d], std)
	initLM(rng, m.p[m.wh:m.wh+d*v], std)
	for _, off := range []int{m.ln1w, m.ln2w, m.lnfw} {
		for i := 0; i < d; i++ {
			m.p[off+i] = 1
		}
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

type lmTape struct {
	ids       []int
	x, r1, r2 []float64
	ln1, ln2  lnTape
	lnf       lnTape
	mha       mhaTape
	ffn       ffnTape
	logits    []float64
}

// forward runs one window. len(ids) is at most the context length.
func (m *lm) forward(ids []int) lmTape {
	t := len(ids)
	if t == 0 || t > m.ctx {
		panic("context length")
	}
	d := m.d
	x := m.embed(ids)
	n1 := lnForward(x, m.w(m.ln1w, d), m.w(m.ln1b, d), t, d)
	ay, attn := mhaForward(n1.y,
		m.w(m.wq, d*d), m.w(m.wk, d*d), m.w(m.wv, d*d), m.w(m.wo, d*d),
		m.w(m.bq, d), m.w(m.bk, d), m.w(m.bv, d), m.w(m.bo, d),
		t, d, m.heads)
	r1 := addVec(x, ay)
	n2 := lnForward(r1, m.w(m.ln2w, d), m.w(m.ln2b, d), t, d)
	fy, ffn := ffnForward(n2.y, m.w(m.w1, d*m.dff), m.w(m.w2, m.dff*d), m.w(m.b1, m.dff), m.w(m.b2, d), t, d, m.dff)
	r2 := addVec(r1, fy)
	nf := lnForward(r2, m.w(m.lnfw, d), m.w(m.lnfb, d), t, d)
	logits := mul(nf.y, m.w(m.wh, d*m.vocab), t, d, m.vocab)
	addBias(logits, m.w(m.bh, m.vocab), t, m.vocab)
	return lmTape{ids: append([]int(nil), ids...), x: x, r1: r1, r2: r2, ln1: n1, ln2: n2, lnf: nf, mha: attn, ffn: ffn, logits: logits}
}

func (m *lm) embed(ids []int) []float64 {
	t, d := len(ids), m.d
	x := make([]float64, t*d)
	emb := m.w(m.emb, m.vocab*d)
	pos := m.w(m.pos, m.ctx*d)
	for i, id := range ids {
		if id < 0 || id >= m.vocab {
			panic("token id")
		}
		for j := 0; j < d; j++ {
			x[i*d+j] = emb[id*d+j] + pos[i*d+j]
		}
	}
	return x
}

// backward accumulates the gradient of the mean token loss.
// invN is 1 over the number of tokens in the whole batch.
// The returned value is the sum of per-token negative log likelihoods.
func (m *lm) backward(tp lmTape, tgt []int, invN float64) float64 {
	t, d, v := len(tp.ids), m.d, m.vocab
	if len(tgt) != t {
		panic("target length")
	}
	dLog := make([]float64, t*v)
	var nll float64
	for i := 0; i < t; i++ {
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
		nll += max + math.Log(sum) - row[tgt[i]]
		invSum := 1 / sum
		for j := 0; j < v; j++ {
			dLog[i*v+j] = math.Exp(row[j]-max) * invSum * invN
		}
		dLog[i*v+tgt[i]] -= invN
	}

	dNf := make([]float64, t*d)
	mulBackward(tp.lnf.y, m.w(m.wh, d*v), dLog, t, d, v, dNf, m.dw(m.wh, d*v))
	accBias(m.dw(m.bh, v), dLog, t, v)
	dR2 := lnBackward(tp.lnf, m.w(m.lnfw, d), m.dw(m.lnfw, d), m.dw(m.lnfb, d), dNf)

	dN2 := ffnBackward(tp.ffn,
		m.w(m.w1, d*m.dff), m.w(m.w2, m.dff*d),
		m.dw(m.w1, d*m.dff), m.dw(m.w2, m.dff*d),
		m.dw(m.b1, m.dff), m.dw(m.b2, d), dR2)
	dR1Skip := lnBackward(tp.ln2, m.w(m.ln2w, d), m.dw(m.ln2w, d), m.dw(m.ln2b, d), dN2)
	dR1 := make([]float64, t*d)
	for i := range dR1 {
		dR1[i] = dR2[i] + dR1Skip[i]
	}

	dN1 := mhaBackward(tp.mha,
		m.w(m.wq, d*d), m.w(m.wk, d*d), m.w(m.wv, d*d), m.w(m.wo, d*d),
		m.dw(m.wq, d*d), m.dw(m.wk, d*d), m.dw(m.wv, d*d), m.dw(m.wo, d*d),
		m.dw(m.bq, d), m.dw(m.bk, d), m.dw(m.bv, d), m.dw(m.bo, d), dR1)
	dXSkip := lnBackward(tp.ln1, m.w(m.ln1w, d), m.dw(m.ln1w, d), m.dw(m.ln1b, d), dN1)

	gEmb := m.dw(m.emb, m.vocab*d)
	gPos := m.dw(m.pos, m.ctx*d)
	for i := 0; i < t; i++ {
		id := tp.ids[i]
		for j := 0; j < d; j++ {
			g := dR1[i*d+j] + dXSkip[i*d+j]
			gEmb[id*d+j] += g
			gPos[i*d+j] += g
		}
	}
	return nll
}

// ce is the mean token negative log likelihood. Gradients accumulate into m.g.
func (m *lm) ce(batch []example) float64 {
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
		sum += m.backward(tp, ex.tgt, inv)
	}
	return sum / float64(n)
}

// sample continues prompt by n bytes drawn from the model.
func (m *lm) sample(rng *rand.Rand, prompt string, n int) string {
	buf := []byte(prompt)
	for range n {
		window := buf
		if len(window) > m.ctx {
			window = window[len(window)-m.ctx:]
		}
		if len(window) == 0 {
			window = []byte{0}
		}
		ids := make([]int, len(window))
		for i, b := range window {
			ids[i] = int(b)
		}
		tp := m.forward(ids)
		row := tp.logits[(len(ids)-1)*m.vocab : len(ids)*m.vocab]
		buf = append(buf, byte(sampleRow(rng, row)))
	}
	return string(buf)
}

func sampleRow(rng *rand.Rand, logits []float64) int {
	max := logits[0]
	for _, v := range logits[1:] {
		if v > max {
			max = v
		}
	}
	var sum float64
	probs := make([]float64, len(logits))
	for i, v := range logits {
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
	return len(logits) - 1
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
