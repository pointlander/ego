// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"math/rand"
	"testing"
)

func TestSIMDKernels(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	shapes := [][3]int{{1, 1, 1}, {2, 3, 6}, {3, 5, 7}, {4, 8, 8}, {2, 9, 13}, {1, 17, 64}}
	for _, shape := range shapes {
		tt, in, out := shape[0], shape[1], shape[2]
		x := randF32(rng, tt*in)
		w := randF32(rng, in*out)
		got := mul(x, w, tt, in, out)
		want := scalarMul(x, w, tt, in, out)
		near32(t, "mul", got, want)

		dy := randF32(rng, tt*out)
		dx := make([]float32, tt*in)
		dw := make([]float32, in*out)
		mulBackward(x, w, dy, tt, in, out, dx, dw)
		sdx := make([]float32, tt*in)
		sdw := make([]float32, in*out)
		scalarMulBackward(x, w, dy, tt, in, out, sdx, sdw)
		near32(t, "dx", dx, sdx)
		near32(t, "dw", dw, sdw)
	}

	for _, n := range []int{0, 1, 3, 4, 5, 7, 8, 64} {
		a := randF32(rng, n)
		b := randF32(rng, n)
		var want float32
		for i := range a {
			want += a[i] * b[i]
		}
		got := dot32(a, b)
		if math.Abs(float64(got-want)) > 1e-5+1e-5*math.Abs(float64(want)) {
			t.Fatalf("dot %d: got %.8g want %.8g", n, got, want)
		}
		var sq float32
		for _, v := range a {
			sq += v * v
		}
		if math.Abs(float64(sumsq(a)-sq)) > 1e-5+1e-5*math.Abs(float64(sq)) {
			t.Fatalf("sumsq %d: got %.8g want %.8g", n, sumsq(a), sq)
		}

		y := append([]float32(nil), b...)
		axpy(0.5, a, y)
		for i := range y {
			b[i] += 0.5 * a[i]
		}
		near32(t, "axpy", y, b)
	}

	a := randF32(rng, 13)
	b := randF32(rng, 13)
	sum := addVec(a, b)
	for i := range a {
		if math.Abs(float64(sum[i]-(a[i]+b[i]))) > 1e-6 {
			t.Fatalf("add %d", i)
		}
	}
	orig := append([]float32(nil), a...)
	scale(-2, a)
	for i := range a {
		if math.Abs(float64(a[i]-(-2*orig[i]))) > 1e-5 {
			t.Fatalf("scale %d", i)
		}
	}

	n := 13
	m := randF32(rng, n)
	v := randF32(rng, n)
	for i := range v {
		v[i] = float32(math.Abs(float64(v[i])))
	}
	p := randF32(rng, n)
	g := randF32(rng, n)
	sm := append([]float32(nil), m...)
	sv := append([]float32(nil), v...)
	sp := append([]float32(nil), p...)
	const b1, b2, invB1, invB2, lr, eps = 0.9, 0.999, 1.1, 1.2, 0.01, 1e-8
	adamStep(m, v, p, g, b1, b2, invB1, invB2, lr, eps)
	for i := range g {
		sm[i] = b1*sm[i] + (1-b1)*g[i]
		sv[i] = b2*sv[i] + (1-b2)*g[i]*g[i]
		sp[i] -= lr * (sm[i] * invB1) / (fsqrt(sv[i]*invB2) + eps)
	}
	near32(t, "adam m", m, sm)
	near32(t, "adam v", v, sv)
	near32(t, "adam p", p, sp)
}

func BenchmarkMul(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	x := randF32(rng, 64*64)
	w := randF32(rng, 64*256)
	b.ResetTimer()
	for b.Loop() {
		mul(x, w, 64, 64, 256)
	}
}

func BenchmarkMulScalar(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	x := randF32(rng, 64*64)
	w := randF32(rng, 64*256)
	b.ResetTimer()
	for b.Loop() {
		scalarMul(x, w, 64, 64, 256)
	}
}

func randF32(rng *rand.Rand, n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(rng.NormFloat64())
	}
	return out
}

func near32(t *testing.T, name string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s length %d want %d", name, len(got), len(want))
	}
	for i := range got {
		diff := math.Abs(float64(got[i] - want[i]))
		tol := 1e-5 + 1e-5*math.Abs(float64(want[i]))
		if diff > tol {
			t.Fatalf("%s %d: got %.8g want %.8g", name, i, got[i], want[i])
		}
	}
}

func scalarMul(x, w []float32, t, in, out int) []float32 {
	y := make([]float32, t*out)
	for ti := 0; ti < t; ti++ {
		for i := 0; i < in; i++ {
			xi := x[ti*in+i]
			if xi == 0 {
				continue
			}
			for j := 0; j < out; j++ {
				y[ti*out+j] += xi * w[i*out+j]
			}
		}
	}
	return y
}

func scalarMulBackward(x, w, dy []float32, t, in, out int, dx, dw []float32) {
	for ti := 0; ti < t; ti++ {
		for i := 0; i < in; i++ {
			xi := x[ti*in+i]
			var s float32
			for j := 0; j < out; j++ {
				g := dy[ti*out+j]
				s += g * w[i*out+j]
				dw[i*out+j] += xi * g
			}
			dx[ti*in+i] += s
		}
	}
}
