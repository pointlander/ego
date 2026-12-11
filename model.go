// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"math/rand"
	"runtime"
	"sync"
)

// Width of each stream. The parameter vector is packed into tokens of
// length dModel. dBot is the width between the two blocks, so the
// autoencoder has to pass every weight through a narrower stream.
const (
	dModel = 8
	dBot   = 6
	dFF    = 32
)

// model is a self-attention layer, a feed-forward layer, a self-attention
// layer, and a feed-forward layer. A parameter vector is split into tokens
// of width dModel. The first feed-forward layer narrows each token to dBot
// and the second restores the width. The loss is mean squared error against
// the input vector, with the target detached.
//
// forward encodes this model's own parameters. encodeAll encodes any other
// vector of the same width, in chunks, and is how the language model is
// autoencoded.
//
// The zero vector reconstructs itself. After every update these parameters
// are projected back to their initial Euclidean norm so the trivial fixed
// point stays off the search sphere.
type model struct {
	p, g []float64
	norm float64

	sa1q, sa1k, sa1v, sa1o int
	ff1w1, ff1w2           int
	sa2q, sa2k, sa2v, sa2o int
	ff2w1, ff2w2           int
}

func newModel(rng *rand.Rand) *model {
	n := 4*dModel*dModel +
		dModel*dFF + dFF*dBot +
		4*dBot*dBot +
		dBot*dFF + dFF*dModel
	if n%dModel != 0 {
		panic("parameter count is not divisible by dModel")
	}
	m := &model{
		p: make([]float64, n),
		g: make([]float64, n),
	}
	o := 0
	take := func(size int) int {
		at := o
		o += size
		return at
	}
	m.sa1q = take(dModel * dModel)
	m.sa1k = take(dModel * dModel)
	m.sa1v = take(dModel * dModel)
	m.sa1o = take(dModel * dModel)
	m.ff1w1 = take(dModel * dFF)
	m.ff1w2 = take(dFF * dBot)
	m.sa2q = take(dBot * dBot)
	m.sa2k = take(dBot * dBot)
	m.sa2v = take(dBot * dBot)
	m.sa2o = take(dBot * dBot)
	m.ff2w1 = take(dBot * dFF)
	m.ff2w2 = take(dFF * dModel)
	if o != n {
		panic("parameter layout does not match the count")
	}

	q1, k1, v1, o1 := m.sa1()
	initNormal(rng, q1, dModel)
	initNormal(rng, k1, dModel)
	initNormal(rng, v1, dModel)
	initNormal(rng, o1, dModel)
	w1, w2 := m.ff1()
	initNormal(rng, w1, dModel)
	initNormal(rng, w2, dFF)
	q2, k2, v2, o2 := m.sa2()
	initNormal(rng, q2, dBot)
	initNormal(rng, k2, dBot)
	initNormal(rng, v2, dBot)
	initNormal(rng, o2, dBot)
	u1, u2 := m.ff2()
	initNormal(rng, u1, dBot)
	initNormal(rng, u2, dFF)

	var sum float64
	for _, v := range m.p {
		sum += v * v
	}
	m.norm = math.Sqrt(sum)
	return m
}

func initNormal(rng *rand.Rand, w []float64, fanIn int) {
	std := 1 / math.Sqrt(float64(fanIn))
	for i := range w {
		w[i] = rng.NormFloat64() * std
	}
}

// tokens is the parameter count divided by the model width.
func (m *model) tokens() int { return len(m.p) / dModel }

func (m *model) w(off, n int) []float64  { return m.p[off : off+n] }
func (m *model) dw(off, n int) []float64 { return m.g[off : off+n] }

func (m *model) sa1() (q, k, v, o []float64) {
	n := dModel * dModel
	return m.w(m.sa1q, n), m.w(m.sa1k, n), m.w(m.sa1v, n), m.w(m.sa1o, n)
}

func (m *model) dsa1() (q, k, v, o []float64) {
	n := dModel * dModel
	return m.dw(m.sa1q, n), m.dw(m.sa1k, n), m.dw(m.sa1v, n), m.dw(m.sa1o, n)
}

func (m *model) sa2() (q, k, v, o []float64) {
	n := dBot * dBot
	return m.w(m.sa2q, n), m.w(m.sa2k, n), m.w(m.sa2v, n), m.w(m.sa2o, n)
}

func (m *model) dsa2() (q, k, v, o []float64) {
	n := dBot * dBot
	return m.dw(m.sa2q, n), m.dw(m.sa2k, n), m.dw(m.sa2v, n), m.dw(m.sa2o, n)
}

func (m *model) ff1() (w1, w2 []float64) {
	return m.w(m.ff1w1, dModel*dFF), m.w(m.ff1w2, dFF*dBot)
}

func (m *model) dff1() (w1, w2 []float64) {
	return m.dw(m.ff1w1, dModel*dFF), m.dw(m.ff1w2, dFF*dBot)
}

func (m *model) ff2() (w1, w2 []float64) {
	return m.w(m.ff2w1, dBot*dFF), m.w(m.ff2w2, dFF*dModel)
}

func (m *model) dff2() (w1, w2 []float64) {
	return m.dw(m.ff2w1, dBot*dFF), m.dw(m.ff2w2, dFF*dModel)
}

// tape is one forward pass. Targets are a detached copy of the parameters.
type tape struct {
	target []float64
	sa1    attnTape
	ff1    ffTape
	sa2    attnTape
	ff2    ffTape
	y      []float64
}

// forward runs the four layers on this model's own packed parameters.
func (m *model) forward() tape { return m.forwardInput(m.p) }

// forwardInput runs the four layers on in. in is copied, and the copy is
// the detached reconstruction target. len(in) must be a multiple of dModel.
func (m *model) forwardInput(in []float64) tape {
	if len(in) == 0 || len(in)%dModel != 0 {
		panic("input length is not divisible by dModel")
	}
	t := len(in) / dModel
	x := append([]float64(nil), in...)
	q1, k1, v1, o1 := m.sa1()
	y1, sa1 := attnForward(x, q1, k1, v1, o1, t, dModel)
	a1, b1 := m.ff1()
	bot, ff1 := ffForward(y1, a1, b1, t, dModel, dFF, dBot)
	q2, k2, v2, o2 := m.sa2()
	y2, sa2 := attnForward(bot, q2, k2, v2, o2, t, dBot)
	a2, b2 := m.ff2()
	y, ff2 := ffForward(y2, a2, b2, t, dBot, dFF, dModel)
	return tape{
		target: append([]float64(nil), in...),
		sa1:    sa1,
		ff1:    ff1,
		sa2:    sa2,
		ff2:    ff2,
		y:      y,
	}
}

// backward writes the gradient of the mean squared error into m.g.
// The reconstruction target is constant. The input is not: it is the
// parameter vector, so its gradient is added back into m.g.
func (m *model) backward(tp tape) float64 {
	for i := range m.g {
		m.g[i] = 0
	}
	n := float64(len(tp.target))
	dy := make([]float64, len(tp.y))
	var sse float64
	for i, v := range tp.y {
		d := v - tp.target[i]
		sse += d * d
		dy[i] = 2 * d / n
	}
	m.apply(tp, dy, m.g)
	return sse / n
}

// encodeAll reconstructs x in chunks longer than this model's own parameter
// vector. Gradients are for gradScale * mean((y-x)^2) over the whole vector,
// with the target detached. Input gradients are added to g and parameter
// gradients are added to m.g. m.g is not cleared. The returned mean squared
// error and relative error are unscaled.
func (m *model) encodeAll(x, g []float64, gradScale float64) (mse, rel float64) {
	if len(x) != len(g) || len(x) == 0 {
		panic("encodeAll input")
	}
	n := len(x)
	padded := n
	if r := padded % dModel; r != 0 {
		padded += dModel - r
	}
	bufX, bufG := x, g
	if padded != n {
		bufX = make([]float64, padded)
		copy(bufX, x)
		bufG = make([]float64, padded)
	}
	// Two self-encoding lengths, so one pass mixes more weights than the
	// autoencoder's own parameter vector.
	chunk := m.tokens() * dModel * 2
	var sse, energy float64
	inv := gradScale * 2 / float64(n)
	type span struct{ off, end int }
	var spans []span
	for off := 0; off < padded; {
		end := off + chunk
		if end > padded {
			end = padded
		}
		spans = append(spans, span{off, end})
		off = end
	}
	// One chunk writes straight into m.g, matching a lone backward pass.
	// Several chunks share the weights and write disjoint input-gradient
	// slices, so each worker keeps its own parameter gradient.
	run := func(off, end int, gAE []float64) (sse, energy float64) {
		wm := *m
		wm.g = gAE
		part := bufX[off:end]
		tp := wm.forwardInput(part)
		dy := make([]float64, len(part))
		for i, yv := range tp.y {
			if off+i >= n {
				continue
			}
			d := yv - tp.target[i]
			sse += d * d
			energy += tp.target[i] * tp.target[i]
			dy[i] = d * inv
		}
		wm.apply(tp, dy, bufG[off:end])
		return sse, energy
	}
	if len(spans) == 1 {
		sse, energy = run(spans[0].off, spans[0].end, m.g)
	} else {
		nwork := runtime.GOMAXPROCS(0)
		if nwork > len(spans) {
			nwork = len(spans)
		}
		partialG := make([][]float64, nwork)
		partialSSE := make([]float64, nwork)
		partialE := make([]float64, nwork)
		var wg sync.WaitGroup
		wg.Add(nwork)
		for w := 0; w < nwork; w++ {
			go func(w int) {
				defer wg.Done()
				gAE := make([]float64, len(m.g))
				var ps, pe float64
				for i := w; i < len(spans); i += nwork {
					s, e := run(spans[i].off, spans[i].end, gAE)
					ps += s
					pe += e
				}
				partialG[w] = gAE
				partialSSE[w] = ps
				partialE[w] = pe
			}(w)
		}
		wg.Wait()
		for w := 0; w < nwork; w++ {
			sse += partialSSE[w]
			energy += partialE[w]
			for i, v := range partialG[w] {
				m.g[i] += v
			}
		}
	}
	if padded != n {
		copy(g, bufG[:n])
	}
	mse = sse / float64(n)
	if energy == 0 {
		return mse, 0
	}
	rel = math.Sqrt(sse / energy)
	return mse, rel
}

// apply backpropagates dy through the four layers.
// Parameter gradients accumulate into m.g. Input gradients accumulate into gIn.
func (m *model) apply(tp tape, dy, gIn []float64) {
	a2, b2 := m.ff2()
	ga2, gb2 := m.dff2()
	dSa2 := ffBackward(tp.ff2, a2, b2, ga2, gb2, dy)
	q2, k2, v2, o2 := m.sa2()
	gq2, gk2, gv2, go2 := m.dsa2()
	dMid := attnBackward(tp.sa2, q2, k2, v2, o2, gq2, gk2, gv2, go2, dSa2)
	a1, b1 := m.ff1()
	ga1, gb1 := m.dff1()
	dSa1 := ffBackward(tp.ff1, a1, b1, ga1, gb1, dMid)
	q1, k1, v1, o1 := m.sa1()
	gq1, gk1, gv1, go1 := m.dsa1()
	dx := attnBackward(tp.sa1, q1, k1, v1, o1, gq1, gk1, gv1, go1, dSa1)
	for i, v := range dx {
		gIn[i] += v
	}
}

// rel is ||y - target|| / ||target||.
func (tp tape) rel() float64 {
	var num, den float64
	for i, v := range tp.y {
		d := v - tp.target[i]
		num += d * d
		den += tp.target[i] * tp.target[i]
	}
	if den == 0 {
		return 0
	}
	return math.Sqrt(num / den)
}

// project restores the parameter norm captured at initialization.
func (m *model) project() {
	var sum float64
	for _, v := range m.p {
		sum += v * v
	}
	n := math.Sqrt(sum)
	if n == 0 || m.norm == 0 {
		return
	}
	s := m.norm / n
	for i := range m.p {
		m.p[i] *= s
	}
}

type attnTape struct {
	x, q, k, v []float64
	a, h, y    []float64
	t, d       int
}

func attnForward(x, wq, wk, wv, wo []float64, t, d int) ([]float64, attnTape) {
	q := mul(x, wq, t, d, d)
	k := mul(x, wk, t, d, d)
	v := mul(x, wv, t, d, d)
	scale := 1 / math.Sqrt(float64(d))
	scores := make([]float64, t*t)
	a := make([]float64, t*t)
	for i := 0; i < t; i++ {
		max := math.Inf(-1)
		for j := 0; j < t; j++ {
			var dot float64
			for c := 0; c < d; c++ {
				dot += q[i*d+c] * k[j*d+c]
			}
			s := dot * scale
			scores[i*t+j] = s
			if s > max {
				max = s
			}
		}
		var sum float64
		for j := 0; j < t; j++ {
			e := math.Exp(scores[i*t+j] - max)
			a[i*t+j] = e
			sum += e
		}
		inv := 1 / sum
		for j := 0; j < t; j++ {
			a[i*t+j] *= inv
		}
	}
	h := make([]float64, t*d)
	for i := 0; i < t; i++ {
		for b := 0; b < d; b++ {
			var s float64
			for j := 0; j < t; j++ {
				s += a[i*t+j] * v[j*d+b]
			}
			h[i*d+b] = s
		}
	}
	y := mul(h, wo, t, d, d)
	return y, attnTape{x: x, q: q, k: k, v: v, a: a, h: h, y: y, t: t, d: d}
}

func attnBackward(tp attnTape, wq, wk, wv, wo, gq, gk, gv, gwo, dy []float64) []float64 {
	t, d := tp.t, tp.d
	dh := make([]float64, t*d)
	mulBackward(tp.h, wo, dy, t, d, d, dh, gwo)

	dA := make([]float64, t*t)
	dV := make([]float64, t*d)
	for i := 0; i < t; i++ {
		for j := 0; j < t; j++ {
			var s float64
			for b := 0; b < d; b++ {
				s += dh[i*d+b] * tp.v[j*d+b]
			}
			dA[i*t+j] = s
		}
	}
	for j := 0; j < t; j++ {
		for b := 0; b < d; b++ {
			var s float64
			for i := 0; i < t; i++ {
				s += tp.a[i*t+j] * dh[i*d+b]
			}
			dV[j*d+b] = s
		}
	}

	dS := make([]float64, t*t)
	for i := 0; i < t; i++ {
		var dot float64
		for j := 0; j < t; j++ {
			dot += tp.a[i*t+j] * dA[i*t+j]
		}
		for j := 0; j < t; j++ {
			aij := tp.a[i*t+j]
			dS[i*t+j] = aij * (dA[i*t+j] - dot)
		}
	}

	scale := 1 / math.Sqrt(float64(d))
	dQ := make([]float64, t*d)
	dK := make([]float64, t*d)
	for i := 0; i < t; i++ {
		for j := 0; j < t; j++ {
			ds := dS[i*t+j] * scale
			for b := 0; b < d; b++ {
				dQ[i*d+b] += ds * tp.k[j*d+b]
				dK[j*d+b] += ds * tp.q[i*d+b]
			}
		}
	}

	dx := make([]float64, t*d)
	mulBackward(tp.x, wq, dQ, t, d, d, dx, gq)
	mulBackward(tp.x, wk, dK, t, d, d, dx, gk)
	mulBackward(tp.x, wv, dV, t, d, d, dx, gv)
	return dx
}

type ffTape struct {
	x, z, h         []float64
	t, in, hid, out int
}

func ffForward(x, w1, w2 []float64, t, in, hid, out int) ([]float64, ffTape) {
	z := mul(x, w1, t, in, hid)
	h := make([]float64, len(z))
	for i, v := range z {
		h[i] = gelu(v)
	}
	y := mul(h, w2, t, hid, out)
	return y, ffTape{x: x, z: z, h: h, t: t, in: in, hid: hid, out: out}
}

func ffBackward(tp ffTape, w1, w2, g1, g2, dy []float64) []float64 {
	dh := make([]float64, tp.t*tp.hid)
	mulBackward(tp.h, w2, dy, tp.t, tp.hid, tp.out, dh, g2)
	dz := make([]float64, len(dh))
	for i, v := range dh {
		dz[i] = v * geluPrime(tp.z[i])
	}
	dx := make([]float64, tp.t*tp.in)
	mulBackward(tp.x, w1, dz, tp.t, tp.in, tp.hid, dx, g1)
	return dx
}

func gelu(x float64) float64 {
	return 0.5 * x * (1 + math.Erf(x/math.Sqrt2))
}

func geluPrime(x float64) float64 {
	cdf := 0.5 * (1 + math.Erf(x/math.Sqrt2))
	pdf := math.Exp(-0.5*x*x) / math.Sqrt(2*math.Pi)
	return cdf + x*pdf
}

// mul computes Y = X W. X is [t, in], W is [in, out], both row-major.
func mul(x, w []float64, t, in, out int) []float64 {
	y := make([]float64, t*out)
	for ti := 0; ti < t; ti++ {
		yrow := y[ti*out : (ti+1)*out]
		xrow := x[ti*in : (ti+1)*in]
		for i := 0; i < in; i++ {
			xi := xrow[i]
			wrow := w[i*out : (i+1)*out]
			for j := 0; j < out; j++ {
				yrow[j] += xi * wrow[j]
			}
		}
	}
	return y
}

// mulBackward accumulates dX and dW for Y = X W.
func mulBackward(x, w, dy []float64, t, in, out int, dx, dw []float64) {
	for ti := 0; ti < t; ti++ {
		dyrow := dy[ti*out : (ti+1)*out]
		xrow := x[ti*in : (ti+1)*in]
		dxrow := dx[ti*in : (ti+1)*in]
		for i := 0; i < in; i++ {
			xi := xrow[i]
			wrow := w[i*out : (i+1)*out]
			dwrow := dw[i*out : (i+1)*out]
			var acc float64
			for j := 0; j < out; j++ {
				g := dyrow[j]
				acc += g * wrow[j]
				dwrow[j] += xi * g
			}
			dxrow[i] += acc
		}
	}
}

// adam is Adam on a Euclidean gradient, followed by a projection onto the
// parameter sphere. The radial component is removed before the update so
// the moment estimates stay tangent to that sphere.
type adam struct {
	m, v        []float64
	t           int
	b1, b2, eps float64
}

func newAdam(n int) *adam {
	return &adam{
		m:   make([]float64, n),
		v:   make([]float64, n),
		b1:  0.9,
		b2:  0.999,
		eps: 1e-8,
	}
}

func (a *adam) step(m *model, lr float64) {
	tangent(m.p, m.g)
	clip(m.g, 1)
	a.update(m.p, m.g, lr)
	m.project()
}

// stepPlain is Adam with gradient clipping and no sphere projection.
func (a *adam) stepPlain(p, g []float64, lr float64) {
	clip(g, 1)
	a.update(p, g, lr)
}

func (a *adam) update(p, g []float64, lr float64) {
	a.t++
	b1t := 1 - math.Pow(a.b1, float64(a.t))
	b2t := 1 - math.Pow(a.b2, float64(a.t))
	for i, gi := range g {
		a.m[i] = a.b1*a.m[i] + (1-a.b1)*gi
		a.v[i] = a.b2*a.v[i] + (1-a.b2)*gi*gi
		p[i] -= lr * (a.m[i] / b1t) / (math.Sqrt(a.v[i]/b2t) + a.eps)
	}
}

func tangent(p, g []float64) {
	var dot, nn float64
	for i := range p {
		dot += g[i] * p[i]
		nn += p[i] * p[i]
	}
	if nn == 0 {
		return
	}
	s := dot / nn
	for i := range g {
		g[i] -= s * p[i]
	}
}

func clip(g []float64, max float64) {
	var sum float64
	for _, v := range g {
		sum += v * v
	}
	n := math.Sqrt(sum)
	if n > max && n > 0 {
		s := max / n
		for i := range g {
			g[i] *= s
		}
	}
}
