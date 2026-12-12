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

const (
	epochs     = 3
	batch      = 16
	aeLR       = 1e-3
	lmLR       = 1e-3
	warmup     = 1200
	sampleTemp = 0.8
	sampleTopK = 40
	nNeg       = 64
	// weightDamp lowers the balanced weight-reconstruction scale so the
	// language-model gradient keeps most of the update.
	weightDamp = 0.25
)

func main() {
	raw, err := loadCorpus("pg100.txt")
	if err != nil {
		fmt.Fprintf(os.Stderr, "ego: %s\n", err)
		os.Exit(1)
	}
	pieces := tokenize(string(raw))
	lex := buildVocab(pieces, 0, vecWidth)
	ids := lex.encode(pieces)
	if len(ids) < 65 {
		fmt.Fprintf(os.Stderr, "ego: corpus is shorter than the context\n")
		os.Exit(1)
	}

	rng := rand.New(rand.NewSource(1))
	ae := newModel(rng)
	cfg := shakespeareConfig(len(lex.tok))
	net := newLM(cfg, lex.vec, rng)
	aeOpt := newAdam(len(ae.p))
	lmOpt := newAdam(len(net.p))
	vecOpt := newAdam(len(net.vecs))

	fmt.Printf("corpus %d bytes %d tokens words %d vector %d\n", len(raw), len(ids), len(lex.tok), lex.width)
	fmt.Printf("autoencoder parameters %d tokens %d bottleneck %d\n", len(ae.p), ae.tokens(), dBot)
	fmt.Printf("transformer parameters %d layers %d width %d ff %d heads %d context %d\n",
		len(net.p), len(net.layers), net.d, net.dff, net.heads, net.ctx)
	fmt.Printf("negatives %d chance nll %.2f\n", nNeg, math.Log(float64(nNeg+1)))

	for step := 1; step <= warmup; step++ {
		selfMSE := ae.backward(ae.forward())
		if math.IsNaN(float64(selfMSE)) {
			fmt.Printf("warmup %d diverged\n", step)
			os.Exit(1)
		}
		aeOpt.step(ae, aeLR)
		if step == 1 || step%200 == 0 {
			fmt.Printf("warmup %5d  self %.6f  rel %.4f\n", step, selfMSE, ae.forward().rel())
		}
	}

	wScale := weightScale(ae, net) * weightDamp
	fmt.Printf("weight loss scale %.6f\n", wScale)

	perStep := batch * net.ctx
	steps := epochs * len(ids) / perStep
	if steps < 1 {
		steps = 1
	}
	fmt.Printf("steps %d epochs %d\n", steps, epochs)

	pos := 0
	prompt := lex.encode(tokenize("To be, or not to be, that is the"))
	for step := 1; step <= steps; step++ {
		examples := nextBatch(ids, &pos, net.ctx, batch)
		loss, selfMSE, weightMSE, weightRel := learn(ae, aeOpt, net, lmOpt, vecOpt, examples, wScale, aeLR, lmLR, rng, nNeg)
		if math.IsNaN(float64(loss)) || math.IsNaN(float64(selfMSE)) || math.IsNaN(float64(weightMSE)) {
			fmt.Printf("step %d diverged\n", step)
			os.Exit(1)
		}
		if step == 1 || step%100 == 0 || step == steps {
			fmt.Printf("step %5d  nll %.4f  self %.6f  weights %.6f  weight rel %.4f\n",
				step, loss, selfMSE, weightMSE, weightRel)
		}
		every := steps / 3
		if every < 1 {
			every = 1
		}
		if step%every == 0 || step == steps {
			got := net.sample(rng, prompt, 40, sampleTemp, sampleTopK)
			fmt.Printf("%s\n", lex.text(got))
		}
	}
}
