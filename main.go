// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"math"
	"math/rand"
	"os"
)

func main() {
	data, err := loadCorpus("pg100.txt")
	if err != nil {
		fmt.Fprintf(os.Stderr, "ego: %s\n", err)
		os.Exit(1)
	}
	rng := rand.New(rand.NewSource(1))
	ae := newModel(rng)
	net := newLM(shakespeareConfig(), rng)
	aeOpt := newAdam(len(ae.p))
	lmOpt := newAdam(len(net.p))

	fmt.Printf("corpus %d bytes\n", len(data))
	fmt.Printf("autoencoder parameters %d tokens %d\n", len(ae.p), ae.tokens())
	fmt.Printf("transformer parameters %d width %d heads %d context %d\n", len(net.p), net.d, net.heads, net.ctx)

	const (
		warmup = 1200
		steps  = 1500
		batch  = 8
		aeLR   = 1e-3
		lmLR   = 1e-3
	)
	// The autoencoder first learns to reconstruct itself. Joint training
	// then keeps that term on its own optimizer step, so the language-model
	// reconstruction does not crowd it out of the clipped gradient.
	for step := 1; step <= warmup; step++ {
		selfMSE := ae.backward(ae.forward())
		if math.IsNaN(selfMSE) {
			fmt.Printf("warmup %d diverged\n", step)
			os.Exit(1)
		}
		aeOpt.step(ae, aeLR)
		if step == 1 || step%200 == 0 {
			fmt.Printf("warmup %5d  self %.6f  rel %.4f\n", step, selfMSE, ae.forward().rel())
		}
	}

	wScale := weightScale(ae, net)
	fmt.Printf("weight loss scale %.6f\n", wScale)

	pos := 0
	for step := 1; step <= steps; step++ {
		examples := nextBatch(data, &pos, net.ctx, batch)
		ce, selfMSE, weightMSE, weightRel := learn(ae, aeOpt, net, lmOpt, examples, wScale, aeLR, lmLR)
		if math.IsNaN(ce) || math.IsNaN(selfMSE) || math.IsNaN(weightMSE) {
			fmt.Printf("step %d diverged\n", step)
			os.Exit(1)
		}
		if step == 1 || step%100 == 0 {
			fmt.Printf("step %5d  ce %.4f  self %.6f  weights %.6f  weight rel %.4f\n",
				step, ce, selfMSE, weightMSE, weightRel)
		}
		if step%500 == 0 || step == steps {
			fmt.Printf("%s\n", net.sample(rng, "To be, or not to be, that is the ", 80))
		}
	}
}
