// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// The numeric kernels use the portable simd package.
// Build and test with GOEXPERIMENT=simd.

package main

import (
	"math"
	"simd"
	"sync"
)

func fsqrt(x float32) float32 { return float32(math.Sqrt(float64(x))) }
func fexp(x float32) float32  { return float32(math.Exp(float64(x))) }
func flog(x float32) float32  { return float32(math.Log(float64(x))) }

func finf() float32 { return float32(math.Inf(-1)) }

func fisNegInf(x float32) bool { return math.IsInf(float64(x), -1) }

var (
	laneOnce sync.Once
	laneN    int
)

func lanes() int {
	laneOnce.Do(func() {
		laneN = simd.BroadcastFloat32s(0).Len()
		if laneN < 1 || laneN > 16 {
			panic("simd width")
		}
	})
	return laneN
}

func hsum(v simd.Float32s) float32 {
	var buf [16]float32
	n := v.Len()
	v.Store(buf[:n])
	var s float32
	for i := 0; i < n; i++ {
		s += buf[i]
	}
	return s
}

func dot32(a, b []float32) float32 {
	n := len(a)
	if n != len(b) {
		panic("dot length")
	}
	w := lanes()
	var acc simd.Float32s
	i := 0
	for ; i+w <= n; i += w {
		acc = simd.LoadFloat32s(a[i:i+w]).MulAdd(simd.LoadFloat32s(b[i:i+w]), acc)
	}
	s := hsum(acc)
	for ; i < n; i++ {
		s += a[i] * b[i]
	}
	return s
}

func sumsq(a []float32) float32 {
	w := lanes()
	var acc simd.Float32s
	i := 0
	for ; i+w <= len(a); i += w {
		v := simd.LoadFloat32s(a[i : i+w])
		acc = v.MulAdd(v, acc)
	}
	s := hsum(acc)
	for ; i < len(a); i++ {
		s += a[i] * a[i]
	}
	return s
}

// axpy adds a*x into y.
func axpy(a float32, x, y []float32) {
	if len(x) != len(y) {
		panic("axpy length")
	}
	if a == 0 {
		return
	}
	w := lanes()
	ab := simd.BroadcastFloat32s(a)
	i := 0
	for ; i+w <= len(x); i += w {
		yv := simd.LoadFloat32s(y[i : i+w])
		xv := simd.LoadFloat32s(x[i : i+w])
		xv.MulAdd(ab, yv).Store(y[i : i+w])
	}
	for ; i < len(x); i++ {
		y[i] += a * x[i]
	}
}

// scale multiplies every element of x by a.
func scale(a float32, x []float32) {
	w := lanes()
	ab := simd.BroadcastFloat32s(a)
	i := 0
	for ; i+w <= len(x); i += w {
		simd.LoadFloat32s(x[i : i+w]).Mul(ab).Store(x[i : i+w])
	}
	for ; i < len(x); i++ {
		x[i] *= a
	}
}

func addVec(a, b []float32) []float32 {
	if len(a) != len(b) {
		panic("add length")
	}
	out := make([]float32, len(a))
	w := lanes()
	i := 0
	for ; i+w <= len(a); i += w {
		simd.LoadFloat32s(a[i : i+w]).Add(simd.LoadFloat32s(b[i : i+w])).Store(out[i : i+w])
	}
	for ; i < len(a); i++ {
		out[i] = a[i] + b[i]
	}
	return out
}

// mul computes Y = X W. X is [t, in], W is [in, out], both row-major.
func mul(x, w []float32, t, in, out int) []float32 {
	y := make([]float32, t*out)
	width := lanes()
	for ti := 0; ti < t; ti++ {
		yrow := y[ti*out : (ti+1)*out]
		xrow := x[ti*in : (ti+1)*in]
		for i := 0; i < in; i++ {
			xi := xrow[i]
			if xi == 0 {
				continue
			}
			xb := simd.BroadcastFloat32s(xi)
			wrow := w[i*out : (i+1)*out]
			j := 0
			for ; j+width <= out; j += width {
				yv := simd.LoadFloat32s(yrow[j : j+width])
				wv := simd.LoadFloat32s(wrow[j : j+width])
				wv.MulAdd(xb, yv).Store(yrow[j : j+width])
			}
			for ; j < out; j++ {
				yrow[j] += xi * wrow[j]
			}
		}
	}
	return y
}

// mulBackward accumulates dX and dW for Y = X W.
func mulBackward(x, w, dy []float32, t, in, out int, dx, dw []float32) {
	width := lanes()
	for ti := 0; ti < t; ti++ {
		dyrow := dy[ti*out : (ti+1)*out]
		xrow := x[ti*in : (ti+1)*in]
		dxrow := dx[ti*in : (ti+1)*in]
		for i := 0; i < in; i++ {
			xi := xrow[i]
			wrow := w[i*out : (i+1)*out]
			dwrow := dw[i*out : (i+1)*out]
			xb := simd.BroadcastFloat32s(xi)
			var acc simd.Float32s
			j := 0
			for ; j+width <= out; j += width {
				gv := simd.LoadFloat32s(dyrow[j : j+width])
				wv := simd.LoadFloat32s(wrow[j : j+width])
				acc = gv.MulAdd(wv, acc)
				dwv := simd.LoadFloat32s(dwrow[j : j+width])
				gv.MulAdd(xb, dwv).Store(dwrow[j : j+width])
			}
			s := hsum(acc)
			for ; j < out; j++ {
				g := dyrow[j]
				s += g * wrow[j]
				dwrow[j] += xi * g
			}
			dxrow[i] += s
		}
	}
}

// adamStep applies one Adam update to m, v, and p from g.
func adamStep(m, v, p, g []float32, b1, b2, invB1, invB2, lr, eps float32) {
	w := lanes()
	b1v := simd.BroadcastFloat32s(b1)
	omb1 := simd.BroadcastFloat32s(1 - b1)
	b2v := simd.BroadcastFloat32s(b2)
	omb2 := simd.BroadcastFloat32s(1 - b2)
	invB1v := simd.BroadcastFloat32s(invB1)
	invB2v := simd.BroadcastFloat32s(invB2)
	lrv := simd.BroadcastFloat32s(lr)
	epsv := simd.BroadcastFloat32s(eps)
	i := 0
	for ; i+w <= len(g); i += w {
		gv := simd.LoadFloat32s(g[i : i+w])
		mv := simd.LoadFloat32s(m[i : i+w]).Mul(b1v).Add(gv.Mul(omb1))
		g2 := gv.Mul(gv)
		vv := simd.LoadFloat32s(v[i : i+w]).Mul(b2v).Add(g2.Mul(omb2))
		mv.Store(m[i : i+w])
		vv.Store(v[i : i+w])
		denom := vv.Mul(invB2v).Sqrt().Add(epsv)
		step := mv.Mul(invB1v).Div(denom).Mul(lrv)
		simd.LoadFloat32s(p[i : i+w]).Sub(step).Store(p[i : i+w])
	}
	for ; i < len(g); i++ {
		m[i] = b1*m[i] + (1-b1)*g[i]
		v[i] = b2*v[i] + (1-b2)*g[i]*g[i]
		p[i] -= lr * (m[i] * invB1) / (fsqrt(v[i]*invB2) + eps)
	}
}
