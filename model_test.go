// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"math/rand"
	"testing"
)

func TestParameterGradient(t *testing.T) {
	m := newModel(rand.New(rand.NewSource(2)))
	tp := m.forward()
	analytic := m.backward(tp)
	got := append([]float32(nil), m.g...)

	// The target is detached, so numerical steps keep the original target
	// and only move parameters in their role as weights and as input.
	target := append([]float32(nil), m.p...)
	// A step of 1e-5 drowns in float32 roundoff. 1e-3 leaves about 2e-4 of noise.
	eps := float32(1e-3)
	var worstI int
	var worstDiff, worstNum float32
	for i := range m.p {
		orig := m.p[i]
		m.p[i] = orig + eps
		lp := lossAt(m, target)
		m.p[i] = orig - eps
		lm := lossAt(m, target)
		m.p[i] = orig
		num := (lp - lm) / (2 * eps)
		diff := float32(math.Abs(float64(num - got[i])))
		tol := 4e-4 + 1e-2*float32(math.Abs(float64(num)))
		if diff > tol && diff > worstDiff {
			worstDiff = diff
			worstNum = num
			worstI = i
		}
	}
	if worstDiff > 0 {
		t.Fatalf("parameter %d: analytic %.6g numerical %.6g loss %.6g", worstI, got[worstI], worstNum, analytic)
	}
}

func TestLossFalls(t *testing.T) {
	m := newModel(rand.New(rand.NewSource(1)))
	opt := newAdam(len(m.p))
	first := m.backward(m.forward())
	const steps = 2000
	var last float32
	for range steps {
		tp := m.forward()
		last = m.backward(tp)
		opt.step(m, 1e-3)
	}
	if last >= first*0.7 {
		t.Fatalf("loss did not fall: start %.6f end %.6f", first, last)
	}
}

func TestEncodeMatchesBackward(t *testing.T) {
	m := newModel(rand.New(rand.NewSource(3)))
	want := m.backward(m.forward())
	gotG := append([]float32(nil), m.g...)
	for i := range m.g {
		m.g[i] = 0
	}
	gIn := make([]float32, len(m.p))
	mse, _ := m.encodeAll(m.p, gIn, 1)
	if math.Abs(float64(mse-want)) > 1e-12 {
		t.Fatalf("mse %.12g want %.12g", mse, want)
	}
	for i := range m.g {
		if math.Abs(float64(m.g[i]+gIn[i]-gotG[i])) > 1e-9 {
			t.Fatalf("grad %d: encode %.6g backward %.6g", i, m.g[i]+gIn[i], gotG[i])
		}
	}
}

func lossAt(m *model, target []float32) float32 {
	tp := m.forward()
	var s float32
	for i, v := range tp.y {
		d := v - target[i]
		s += d * d
	}
	return s / float32(len(target))
}
