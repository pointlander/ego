// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"math"
	"math/rand"
)

func main() {
	rng := rand.New(rand.NewSource(1))
	m := newModel(rng)
	opt := newAdam(len(m.p))
	fmt.Printf("parameters %d\n", len(m.p))
	fmt.Printf("tokens %d\n", m.tokens())
	fmt.Printf("width %d bottleneck %d feedforward %d\n", dModel, dBot, dFF)
	fmt.Printf("parameter norm %.6f\n", m.norm)

	const steps = 8000
	const lr = 1e-3
	for step := 1; step <= steps; step++ {
		tp := m.forward()
		l := m.backward(tp)
		if math.IsNaN(l) || math.IsInf(l, 0) {
			fmt.Printf("step %d diverged\n", step)
			return
		}
		opt.step(m, lr)
		if step == 1 || step%200 == 0 {
			fmt.Printf("step %5d  loss %.6f  relative error %.4f\n", step, l, tp.rel())
		}
	}
}
