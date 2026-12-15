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

#include <math.h>
#include <uxhw.h>

#include "posteriordb-random.h"

double
posteriorDBRandomUniform(void)
{
	return UxHwDoubleUniformDist(0.0, 1.0);
}

double
posteriorDBRandomNormal(void)
{
	return UxHwDoubleGaussDist(0.0, 1.0);
}

size_t
posteriorDBResampleIndex(const double * logWeights, double maxLogWeight, size_t numberOfSamples)
{
	double  sumW = 0.0;
	double  targetW;
	double  cumSum;
	size_t  ii;

	if (numberOfSamples == 0)
	{
		return 0;
	}

	for (ii = 0; ii < numberOfSamples; ii++)
	{
		sumW += exp(logWeights[ii] - maxLogWeight);
	}

	if (!(sumW > 0.0))
	{
		/*
		 *	All weights underflowed; fall back to uniform.
		 */
		return (size_t) (posteriorDBRandomUniform() * (double) numberOfSamples);
	}

	targetW = posteriorDBRandomUniform() * sumW;
	cumSum  = 0.0;

	for (ii = 0; ii < numberOfSamples; ii++)
	{
		cumSum += exp(logWeights[ii] - maxLogWeight);

		if (cumSum >= targetW)
		{
			return ii;
		}
	}

	return numberOfSamples - 1;
}
