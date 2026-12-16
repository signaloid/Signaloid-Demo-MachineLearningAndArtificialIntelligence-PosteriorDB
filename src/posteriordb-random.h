/*
 *	Copyright (c) 2026, Signaloid.
 *
 *	Permission is hereby granted, free of charge, to any person obtaining a copy
 *	of this software and associated documentation files (the "Software"), to deal
 *	in the Software without restriction, including without limitation the rights
 *	to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *	copies of the Software, and to permit persons to whom the Software is
 *	furnished to do so, subject to the following conditions:
 *
 *	The above copyright notice and this permission notice shall be included in all
 *	copies or substantial portions of the Software.
 *
 *	THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *	IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *	FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *	AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *	LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *	OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *	SOFTWARE.
 */

#pragma once

#include <stddef.h>

/*
 *	Random draws for the Monte Carlo (importance-sampling) kernels. They come
 *	from the UxHw distribution constructors, which the native build takes from
 *	the compatibility shim in `submodules/compat`: its generator is the GSL
 *	default, set with the `GSL_RNG_TYPE` and `GSL_RNG_SEED` environment
 *	variables and seeded from the clock when `GSL_RNG_SEED` is not set.
 */

/**
 *	@brief	Draw from Uniform(0, 1).
 *
 *	@return	double	: A draw from Uniform(0, 1).
 */
double
posteriorDBRandomUniform(void);

/**
 *	@brief	Draw from the standard normal distribution.
 *
 *	@return	double	: A draw from N(0, 1).
 */
double
posteriorDBRandomNormal(void);

/**
 *	@brief	Multinomial-resample one index from a weighted-sample population.
 *
 *		Given log-weights and the maximum log-weight (used as a numerical
 *		shift to keep `exp` from overflowing), draw one index `i` with
 *		probability proportional to `exp(logWeights[i] - maxLogWeight)`.
 *		Used by the Monte Carlo paths to convert their weighted IS samples
 *		into a single posterior draw per outer iteration; the calling
 *		benchmark writes that draw to `result->primaryOutput` so that the
 *		demo's `data.out` (which collects K such draws across K outer
 *		iterations) is a sample from the posterior, not a sample of the
 *		IS estimator's mean.
 *
 *	@param	logWeights	: Array of log-likelihood weights.
 *	@param	maxLogWeight	: Maximum value in `logWeights` (precomputed).
 *	@param	numberOfSamples	: Length of the array.
 *	@return	size_t		: A picked index in [0, numberOfSamples).
 */
size_t
posteriorDBResampleIndex(const double * logWeights, double maxLogWeight, size_t numberOfSamples);
