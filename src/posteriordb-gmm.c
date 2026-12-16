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
 *
 *	The data set and model in this file are from PosteriorDB
 *	(https://github.com/stan-dev/posteriordb), posterior
 *	low_dim_gauss_mix-low_dim_gauss_mix, which is distributed under the
 *	following license:
 *
 *	Copyright (c) 2011-2024, Stan Developers and their Assignees
 *	All rights reserved.
 *
 *	Redistribution and use in source and binary forms, with or without
 *	modification, are permitted provided that the following conditions are
 *	met:
 *
 *	- Redistributions of source code must retain the above copyright
 *	notice, this list of conditions and the following disclaimer.
 *
 *	- Redistributions in binary form must reproduce the above copyright
 *	notice, this list of conditions and the following disclaimer in the
 *	documentation and/or other materials provided with the distribution.
 *
 *	- Neither the name of the copyright holder nor the names of its
 *	contributors may be used to endorse or promote products derived from
 *	this software without specific prior written permission.
 *
 *	THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *	"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *	LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 *	A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 *	HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 *	SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 *	LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 *	DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 *	THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 *	(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 *	OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/*
 *	Gaussian Mixture Model (2-component) benchmark.
 *
 *	Model:
 *		mu[1], mu[2] ~ normal(0, 2) with ordering constraint mu[1] < mu[2]
 *		sigma[1], sigma[2] ~ half_normal(0, 2)
 *		theta ~ beta(5, 5)
 *		y[n] ~ theta * N(mu1, sigma1) + (1 - theta) * N(mu2, sigma2)
 *
 *	Parameters: mu1, mu2, sigma1, sigma2, theta (5 total)
 *
 *	Reference: PosteriorDB low_dim_gauss_mix-low_dim_gauss_mix
 */

#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <uxhw.h>

#include "posteriordb-benchmarks.h"
#include "posteriordb-random.h"
#include "posteriordb-distributions.h"

enum
{
	kGmmN               = 1000,
	kGmmNumParameters   = 5,
	kGmmNumNormalDraws  = 4
};

static const double kGmmPriorSdMu = 2.0;

typedef struct
{
	double  mu1;
	double  mu2;
	double  sigma1;
	double  sigma2;
	double  theta;
} GmmParameters;

static const double kGmmObservedY[kGmmN] = {
	-3.585430, 3.116252,  3.554299,  1.566158,  -3.609969, -2.567008, -2.550693, 3.460005,
	-3.274038, 3.211660,  0.741702,  -2.202885, -1.360558, 2.252609,  -2.697093, -3.559241,
	-3.415095, -2.472470, -1.772602, -4.347816, -2.038775, 3.840698,  -1.931398, 2.848792,
	4.541293,  -3.036831, -2.704475, -1.362339, -3.380548, 4.395377,  -3.594309, -1.316642,
	-2.559489, 4.467203,  -4.422290, -2.838457, -1.317775, -2.803521, -2.193716, -3.514090,
	-4.658872, 2.792175,  -2.179725, -2.602406, -1.336300, -2.836947, -3.126878, 3.002454,
	-1.284408, -3.110022, -4.033095, 2.174597,  -5.948641, 3.448620,  3.194897,  -3.541884,
	-3.568801, -3.285443, -3.173427, 3.015540,  -1.933142, -1.631458, -2.966504, -3.793378,
	1.854655,  -1.365832, 2.024543,  2.809918,  3.979799,  -0.749668, -3.273330, 3.263052,
	3.539767,  2.324310,  2.139909,  -2.513285, -1.913877, -4.469676, 1.802343,  3.824543,
	-3.048482, -3.579930, -3.728029, -3.265018, -3.070854, -3.636950, -2.740559, -1.988788,
	-2.962686, -2.044454, 1.748065,  -1.616415, -3.860164, -2.737647, 2.397664,  -2.160411,
	-1.976431, -0.656406, 2.565986,  -3.687483, 3.518887,  -3.312286, -3.832863, -1.760415,
	-2.219010, -4.276430, -2.608249, -2.082344, -5.368195, -3.058235, -3.854560, -2.236326,
	-1.740120, -3.142355, -2.631624, 2.126964,  -2.066238, -2.384502, -3.154695, 3.051415,
	-2.264264, -5.266578, -1.811499, 3.145898,  1.826241,  3.546901,  -2.023188, 2.728048,
	-4.031551, -1.972043, 2.208066,  -1.754153, 3.881917,  -1.624610, -1.424083, -3.643889,
	-1.875604, -2.545187, 3.080969,  2.629557,  -0.993497, -1.682350, -2.788209, -3.678101,
	-3.655485, -0.944196, -2.965860, -1.999433, -1.645440, -2.653597, 2.370042,  -1.542131,
	2.687764,  -2.688740, -2.971333, 2.260343,  1.344856,  -4.836970, -1.874698, -5.229780,
	5.034315,  -3.389096, 3.566986,  4.183638,  2.659848,  -2.140085, -4.113001, -2.049884,
	2.224404,  1.818358,  -3.285160, -3.492926, -1.111860, -2.119628, 4.886577,  -1.673221,
	-4.132296, -2.643648, 1.807265,  -2.869732, -1.962629, 2.673113,  -0.969774, -2.768223,
	2.573780,  3.055554,  2.979206,  -2.084904, 3.731338,  -3.948847, 1.992455,  -4.025458,
	-3.641945, 2.173086,  -2.974717, -2.013518, -3.000074, 3.116678,  -1.145065, -1.628370,
	-3.538381, 2.389398,  -1.886637, 4.247539,  -3.772450, -3.240855, -6.129612, -2.203114,
	-2.984210, 2.738625,  1.906727,  -4.246741, -2.067920, 4.028024,  -2.642415, -3.438680,
	3.279069,  -2.419051, -4.095438, -2.883184, -3.852941, -2.561318, -2.866248, -2.631380,
	1.816954,  3.636453,  3.023168,  3.912923,  -2.535486, -3.808683, 1.185607,  -2.469288,
	3.328985,  1.516577,  2.110422,  -3.057087, -3.157850, 2.707922,  4.657362,  2.236087,
	-3.139684, -3.001467, -3.382591, 2.605239,  -3.257074, 3.051385,  3.179834,  1.878721,
	-3.565627, -3.967434, 4.373353,  -2.412493, -0.783804, -1.128389, -3.066541, 1.935066,
	-2.736638, -0.616248, -3.760649, -2.375853, 2.395084,  2.669847,  4.039310,  -2.521509,
	0.815344,  2.921800,  3.415670,  -2.603279, -1.069393, -3.302492, -2.867598, -2.979751,
	-2.731434, -3.617230, -3.034012, -2.089526, -4.031491, -3.919085, 3.915679,  3.021156,
	2.566235,  4.363351,  3.826517,  -2.944289, -3.161283, -4.537674, -3.266638, -1.639102,
	-1.818898, -3.766017, -2.977175, 2.332084,  -2.608089, 2.577328,  3.782025,  -0.960678,
	-3.427869, -1.210001, -2.020999, 4.736025,  3.494679,  2.913552,  -3.859374, -3.399834,
	-1.441594, -3.165686, -2.889743, -2.320978, -4.282439, 4.852058,  -1.629798, 2.269768,
	3.924230,  -3.476318, 3.289811,  -3.174338, 3.757611,  -3.287027, 3.521967,  -1.856576,
	-2.382983, -6.017658, 3.000015,  2.199487,  -2.545602, -3.099181, -3.396555, 2.892191,
	-2.836531, -1.743868, -4.210019, -2.714632, 3.021459,  2.144581,  -4.091108, 4.040188,
	-3.306320, 2.556754,  -1.926988, -2.769431, 3.969610,  -2.708804, -2.995208, 3.284543,
	-2.165956, 0.610898,  -3.245199, -2.111507, 1.131276,  -2.125412, -2.068084, -4.936918,
	3.927126,  3.173420,  3.350195,  -4.069709, 0.788120,  -2.266287, -2.463325, -2.578168,
	-1.387284, -3.447268, -3.066518, -1.557093, -2.552597, -2.023995, -3.370625, -3.455918,
	-3.420756, 5.056956,  -2.027566, -4.262424, -2.448153, 2.425965,  -3.903291, -3.188591,
	-1.339652, 3.115383,  -2.074050, 1.464362,  -3.110003, 3.810147,  -3.176931, -4.524349,
	1.934192,  -3.132902, 6.017192,  -2.301794, -1.165335, -3.233622, 1.448943,  -4.422645,
	-2.866353, -4.139758, -1.519859, 1.512415,  -4.050818, -3.100692, 1.892916,  -2.456855,
	-2.850257, 2.863248,  4.872293,  4.107347,  -0.979680, -1.453864, -1.991687, -2.401572,
	-2.969776, -2.992376, -1.993591, -2.785706, 2.672925,  -1.938146, -2.574707, 2.830438,
	2.969379,  -3.456526, -0.304162, 3.754063,  -3.104659, -2.175972, 2.119286,  3.097723,
	-2.582562, -3.874187, -3.437564, 1.413462,  3.877525,  4.273867,  2.770438,  -2.413828,
	2.821866,  -2.147638, 2.278138,  -0.497692, -1.935885, -3.806859, -1.241203, -2.989091,
	-4.231573, -4.160612, 1.772754,  2.516469,  1.676889,  -3.763376, 1.376320,  -4.604590,
	2.110046,  -0.248543, 3.059292,  2.590388,  -2.807236, -3.983916, -3.283623, 3.138826,
	-2.010677, -3.835429, 1.997549,  3.365070,  -1.207990, -4.213437, 2.168825,  -2.984073,
	2.003519,  -1.776764, -1.934802, -2.757521, -3.856068, 1.438259,  2.671510,  -1.883088,
	-1.492308, -3.410697, 4.489343,  -4.108023, 3.051045,  -2.949974, 2.435263,  -3.331006,
	-2.093943, -1.764601, 3.352978,  -1.371138, -3.194958, 4.564119,  -2.627291, -3.872129,
	-2.862381, 1.356805,  -2.251683, -2.351260, 3.423093,  3.683472,  2.998617,  4.015772,
	-2.235595, -3.016297, -3.377539, -0.988648, 3.493428,  -1.067630, 3.861174,  -2.714548,
	-4.574339, -3.718054, -2.135228, -3.580985, -2.849126, -2.520659, 2.115549,  -4.107517,
	-2.779084, 3.465365,  2.231938,  -2.019028, -3.678401, 1.640259,  -2.852781, 4.000069,
	2.938372,  -3.058656, -3.915507, -2.728605, 2.914435,  -3.909320, -2.423674, 1.728987,
	-2.738930, -2.242692, -4.809699, 2.638476,  3.233611,  1.705099,  -0.307239, 3.630901,
	1.963646,  -2.226886, -4.022996, 4.516437,  -3.294331, -1.805610, -2.561950, 1.351659,
	3.505114,  -4.301216, 2.461755,  1.669068,  4.822637,  1.985128,  -1.297792, -1.925770,
	-1.405683, -3.713387, -3.266940, -3.796500, 2.534074,  -3.507809, -1.360046, -2.065376,
	3.985747,  2.336429,  -2.657105, -3.183846, -3.399315, 2.272222,  -1.351389, -2.912349,
	-1.237101, -2.343257, -2.139069, 2.036231,  0.258495,  -1.400983, -1.909056, -3.527999,
	3.560178,  3.022406,  -2.442367, 3.628583,  -2.185344, -3.951761, -4.465151, -2.450709,
	4.415760,  4.078210,  -2.707609, 2.804815,  -2.438524, -2.843579, -2.390605, 3.308597,
	-3.573907, -1.156030, 3.079379,  -2.772678, -2.980713, -2.554975, 1.505303,  2.235451,
	4.772407,  2.053020,  -1.850306, -3.266442, 0.610385,  -2.860866, 4.550575,  -2.743990,
	-1.707354, -2.479929, 3.365461,  0.015425,  3.528469,  4.659148,  -2.988761, -3.404202,
	2.236437,  -3.582159, 3.634573,  3.596720,  2.453278,  -4.236545, 2.477720,  2.653146,
	-1.985966, -4.327447, -4.011124, 2.600845,  -3.394465, -1.873449, -3.979313, -3.182865,
	-1.739932, 2.570346,  0.694362,  3.735525,  0.714174,  -3.191554, 1.963466,  -2.041398,
	-3.483964, -2.444708, -2.216344, -1.179426, 2.578120,  -4.290384, 3.552725,  -3.182566,
	2.755791,  -3.087750, 3.188898,  1.554886,  3.478712,  -4.516282, 2.801516,  2.624277,
	-2.670558, -3.664324, -4.724888, 2.187944,  4.016472,  -2.271776, -3.250069, -2.394333,
	2.251560,  -1.270983, 2.136849,  4.264089,  1.712918,  3.893483,  1.179112,  -1.438398,
	2.774825,  -1.772762, 2.191204,  3.653417,  3.352701,  5.075883,  3.718428,  -1.618478,
	-1.419154, 3.007105,  -2.202501, 1.274453,  4.057780,  -1.205620, -1.327616, -2.418313,
	0.598605,  2.260914,  -2.761871, -4.699907, -2.629770, -1.714762, 1.469675,  2.893517,
	-1.344648, 2.038542,  3.940170,  -1.322475, 3.367155,  2.726950,  -4.786693, -2.521002,
	-1.725549, -3.572684, 1.908751,  -1.981416, 4.677558,  -1.158029, -4.221123, 2.380956,
	-2.039828, -1.010100, 1.040826,  3.367778,  -2.877156, -1.781942, -1.875394, 4.328392,
	-1.176990, -1.933292, -2.355919, 0.739549,  -3.167465, -2.978374, 2.915669,  -1.763854,
	-2.022245, -1.940027, 2.952157,  1.719425,  3.441580,  -2.939674, 2.510816,  -1.642158,
	-2.845832, -3.940268, 2.034043,  -2.995059, -2.016482, 3.490701,  3.579861,  2.901400,
	3.284417,  2.822351,  -1.692262, -2.560959, -1.816642, -2.092690, -2.437637, -4.577428,
	-2.785094, -4.764769, 2.111811,  2.416790,  -3.624091, 3.134875,  -3.787218, 3.088773,
	-3.964651, 3.360875,  -2.090302, -2.860411, -1.794051, -2.692598, 2.686036,  3.472030,
	4.999829,  -1.771563, -2.299032, -4.057801, 3.590913,  3.589488,  -3.434677, -1.533324,
	-3.563641, -3.114347, -1.261253, -3.825314, -3.225482, -1.889997, 2.260880,  3.124294,
	-1.697533, 1.934057,  2.830396,  2.640744,  -2.681863, -2.719393, -3.004712, 1.996728,
	-4.240792, 2.084467,  -2.812005, -4.262290, 2.406579,  -2.767752, 3.573222,  -2.220447,
	-3.245650, -2.995452, -2.719983, 3.052060,  2.198255,  -2.803910, -2.644805, 4.428031,
	-3.261194, -1.720993, 2.812140,  -3.911384, -3.699859, -2.169824, 4.696171,  1.096323,
	2.324548,  4.974068,  -1.493835, -3.125976, -1.546918, 1.006068,  -3.398923, 3.252739,
	-1.475963, -4.082962, -3.220294, -3.349563, -3.677300, 4.086182,  -3.386548, -2.187342,
	-2.125699, -4.177166, 0.244067,  -1.240496, -1.220599, 3.746567,  -2.373546, 1.623069,
	-1.361918, -0.832877, -1.546806, 2.715481,  -2.440463, 3.916224,  -3.679244, -3.682540,
	-2.758584, -3.012092, 3.084262,  -3.327837, 2.388434,  -2.441238, 2.868112,  -4.006853,
	6.162731,  2.340663,  1.956325,  -2.116148, -1.883101, -1.614581, -1.559505, -2.314103,
	-0.500755, 0.253357,  -2.946043, -2.184446, -3.559357, -2.668813, -1.995950, 4.090970,
	3.397322,  0.164709,  2.172895,  -0.845129, 1.722128,  2.750326,  -1.846683, -2.132588,
	2.394918,  -2.594988, -1.093586, -5.236440, -2.841414, -3.146450, -2.971208, -4.741078,
	-1.108028, 2.812036,  -2.612446, -3.171783, 2.898403,  -2.152129, -3.797828, 3.011571,
	3.396390,  2.791592,  -3.730712, -3.375979, -2.135113, -1.800765, -3.252471, -3.663036,
	4.668085,  -2.808164, -4.102093, -2.277125, 1.605196,  -3.418681, -4.310032, -3.687709,
	3.508394,  -2.558757, 1.911437,  2.705323,  1.494786,  -2.219824, 3.882230,  3.666382,
	-3.469764, 3.010404,  2.556876,  -1.764596, -2.223689, 4.145991,  -4.683120, -2.214216,
	3.145321,  3.211265,  -2.837101, 3.517852,  -2.839124, -4.085758, 1.476570,  -3.391402,
	2.989528,  -2.732428, 2.831376,  2.941609,  2.682599,  -5.295824, -2.968320, 3.959259,
	-3.267743, -3.940738, 2.300460,  4.095084,  2.454891,  3.246643,  5.679461,  3.183691,
	2.603474,  -2.674645, -3.840344, -0.535242, 2.662799,  -2.513578, 3.245123,  -4.283423,
	2.906345,  -5.076069, -1.324807, 3.301852,  -3.687546, 1.985063,  -1.765221, -1.983111,
	-1.041727, -1.582320, 1.495584,  -1.174967, 3.431762,  -2.517689, 1.813234,  -2.353952,
	-4.213647, -2.974834, -2.997647, -3.007971, -3.740033, 2.169096,  -3.216420, 4.308259,
	-2.167041, 3.291050,  -2.537329, -1.872597, 3.754194,  -2.178291, -0.637318, -1.188663,
	1.511843,  2.345396,  1.008443,  -1.630661, -4.352339, 3.409361,  2.750023,  0.760844
};

/*
 *	Generic-Laplace-IS plumbing for the mu1 posterior. Same shared
 *	helper as the other active benchmarks; for GMM the helper finds an
 *	approximate mode and Hessian (the mixture log-posterior is not
 *	exactly quadratic), and IS weights are non-trivial.
 */
static int      gmmLaplaceCacheReady        = 0;
static double   gmmLaplaceCachedMode        = 0.0;
static double   gmmLaplaceCachedProposalStd = 1.0;

static double
gmmLogLikelihood(const GmmParameters * params);

static double
gmmLogPosterior(double mu1, const void * args)
{
	GmmParameters   probe;
	double          logLik;
	double          logPrior;
	double          priorVar = kGmmPriorSdMu * kGmmPriorSdMu;

	(void) args;

	probe.mu1       = mu1;
	probe.mu2       = 2.0;
	probe.sigma1    = 2.0;
	probe.sigma2    = 2.0;
	probe.theta     = 0.5;

	logLik      = gmmLogLikelihood(&probe);
	logPrior    = -0.5 * mu1 * mu1 / priorVar - 0.5 * log(2.0 * M_PI * priorVar);

	return logLik + logPrior;
}

static void
gmmComputeLaplaceCache(void)
{
	if (gmmLaplaceCacheReady)
	{
		return;
	}

	posteriorDBNumericalLaplaceApprox(
		gmmLogPosterior, NULL,
		-3.0 * kGmmPriorSdMu,
		3.0 * kGmmPriorSdMu,
		200,
		&gmmLaplaceCachedMode,
		&gmmLaplaceCachedProposalStd
	);
	gmmLaplaceCacheReady = 1;

	return;
}

static double
gmmGetCachedMode(void)
{
	gmmComputeLaplaceCache();

	return gmmLaplaceCachedMode;
}

static double
gmmGetCachedProposalStd(void)
{
	gmmComputeLaplaceCache();

	return gmmLaplaceCachedProposalStd;
}

static double
gmmLogLikelihood(const GmmParameters * params)
{
	double  logLik = 0.0;
	size_t  dataIndex;

	for (dataIndex = 0; dataIndex < kGmmN; dataIndex++)
	{
		double  logP1   = posteriorDBLogNormalPdf(kGmmObservedY[dataIndex], params->mu1, params->sigma1);
		double  logP2   = posteriorDBLogNormalPdf(kGmmObservedY[dataIndex], params->mu2, params->sigma2);

		logLik += posteriorDBLogMix(params->theta, logP1, logP2);
	}

	return logLik;
}

void
posteriorDBRunGmmMonteCarlo(
	size_t                          numberOfSamples,
	PosteriorDBBenchmarkResult *    result)
{
	GmmParameters * samples;
	double *        logWeights;
	double          maxLogWeight    = -DBL_MAX;
	double          sumWeights      = 0.0;
	size_t          sampleIndex;
	size_t          paramIndex;
	double *        sumValues;
	double *        sumSquares;
	double *        minValues;
	double *        maxValues;

	samples     = (GmmParameters *) malloc(numberOfSamples * sizeof(GmmParameters));
	logWeights  = (double *) malloc(numberOfSamples * sizeof(double));
	sumValues   = (double *) calloc(kGmmNumParameters, sizeof(double));
	sumSquares  = (double *) calloc(kGmmNumParameters, sizeof(double));
	minValues   = (double *) malloc(kGmmNumParameters * sizeof(double));
	maxValues   = (double *) malloc(kGmmNumParameters * sizeof(double));

	if (samples == NULL || logWeights == NULL || sumValues == NULL ||
	    sumSquares == NULL || minValues == NULL || maxValues == NULL)
	{
		fprintf(stderr, "Error: Memory allocation failed in gmm\n");
		exit(EXIT_FAILURE);
	}

	for (paramIndex = 0; paramIndex < kGmmNumParameters; paramIndex++)
	{
		minValues[paramIndex]   = DBL_MAX;
		maxValues[paramIndex]   = -DBL_MAX;
	}

	/*
	 *	Generic Bayesian MC for the mu1 posterior: Laplace-IS.
	 *	Per the README nuisance-handling spec, fix mu2 = 2, sigma1 =
	 *	sigma2 = 2, and theta = 0.5 (the prior medians/means). The
	 *	per-observation likelihood is then a 0.5/0.5 mixture of
	 *	N(y_i | mu1, 2) and N(y_i | 2, 2) -- genuinely non-conjugate.
	 *
	 *	1. Find the posterior mode by coarse grid search across the
	 *	   prior 3-sigma support (no closed form here).
	 *	2. Approximate the Hessian at the mode by finite differences.
	 *	3. Use Laplace approximation N(mode, sqrt(-1/H)) as the IS
	 *	   proposal; sample, weight by prior * lik / proposal,
	 *	   resample one.
	 *
	 *	Unlike the conjugate active benchmarks, here Laplace
	 *	approximation is NOT exact -- the mixture log-posterior is not
	 *	exactly quadratic, so weights vary and IS does real corrective
	 *	work.
	 *
	 *	Mode and Hessian depend only on the (fixed) data + nuisance
	 *	values, so cache them at file scope: the outer-loop architecture
	 *	in main.c calls this function K times per process for `-M K`,
	 *	and the mode-finding shouldn't be redone each time.
	 */
	{
		double  mode        = gmmGetCachedMode();
		double  proposalStd = gmmGetCachedProposalStd();
		double  priorVar    = kGmmPriorSdMu * kGmmPriorSdMu;

		for (sampleIndex = 0; sampleIndex < numberOfSamples; sampleIndex++)
		{
			GmmParameters * pp  = &samples[sampleIndex];
			double          mu1 = mode + proposalStd * posteriorDBRandomNormal();
			double          logLik;
			double          logPrior;
			double          logProposal;

			pp->mu1     = mu1;
			pp->mu2     = 2.0;
			pp->sigma1  = 2.0;
			pp->sigma2  = 2.0;
			pp->theta   = 0.5;

			logLik      = gmmLogLikelihood(pp);
			logPrior    = -0.5 * mu1 * mu1 / priorVar;
			logProposal = -0.5 * (mu1 - mode) * (mu1 - mode) / (proposalStd * proposalStd);

			logWeights[sampleIndex] = logPrior + logLik - logProposal;

			if (logWeights[sampleIndex] > maxLogWeight)
			{
				maxLogWeight = logWeights[sampleIndex];
			}
		}
	}

	/*
	 *	Pass 2: Compute weighted statistics.
	 */
	for (sampleIndex = 0; sampleIndex < numberOfSamples; sampleIndex++)
	{
		double  weight = exp(logWeights[sampleIndex] - maxLogWeight);
		double  paramValues[kGmmNumParameters];

		sumWeights += weight;

		paramValues[0]  = samples[sampleIndex].mu1;
		paramValues[1]  = samples[sampleIndex].mu2;
		paramValues[2]  = samples[sampleIndex].sigma1;
		paramValues[3]  = samples[sampleIndex].sigma2;
		paramValues[4]  = samples[sampleIndex].theta;

		for (paramIndex = 0; paramIndex < kGmmNumParameters; paramIndex++)
		{
			sumValues[paramIndex]   += weight * paramValues[paramIndex];
			sumSquares[paramIndex]  += weight * paramValues[paramIndex] * paramValues[paramIndex];

			if (paramValues[paramIndex] < minValues[paramIndex])
			{
				minValues[paramIndex] = paramValues[paramIndex];
			}

			if (paramValues[paramIndex] > maxValues[paramIndex])
			{
				maxValues[paramIndex] = paramValues[paramIndex];
			}
		}
	}

	/*
	 *	Normalize and populate result.
	 */
	result->parameterCount      = kGmmNumParameters;
	result->parameterNames[0]   = "mu1";
	result->parameterNames[1]   = "mu2";
	result->parameterNames[2]   = "sigma1";
	result->parameterNames[3]   = "sigma2";
	result->parameterNames[4]   = "theta";

	for (paramIndex = 0; paramIndex < kGmmNumParameters; paramIndex++)
	{
		result->means[paramIndex]       = sumValues[paramIndex] / sumWeights;
		result->variances[paramIndex]   = (sumSquares[paramIndex] / sumWeights)
		                                  - (result->means[paramIndex] * result->means[paramIndex]);
		result->mins[paramIndex]    = minValues[paramIndex];
		result->maxes[paramIndex]   = maxValues[paramIndex];
	}

	{
		size_t pickedIdx = posteriorDBResampleIndex(
			logWeights, maxLogWeight, numberOfSamples
		);

		result->primaryOutput = samples[pickedIdx].mu1;
	}

	free(samples);
	free(logWeights);
	free(sumValues);
	free(sumSquares);
	free(minValues);
	free(maxValues);

	return;
}

/*
 *	UxHw single-shot path for GMM.
 *
 *	The mixture log-likelihood is genuinely non-conjugate, so we use
 *	BayesLaplace's documented importance-sampling-via-Bayes pattern:
 *	statisticalModel(theta) returns N(0, sigma(theta)) where
 *	sigma(theta) = exp(-(logLik(theta) - logLikRef)). The Gaussian
 *	density at observedData=0 is then proportional to
 *	exp(logLik(theta) - logLikRef), and BayesLaplace produces
 *	posterior ~ prior * exp(logLik). The constant logLikRef is chosen
 *	to keep sigma in IEEE 754 range; we precompute it as the
 *	log-likelihood at the prior mean, which is a stable reference.
 *	(Earlier versions of this demo used logLik / N as the exponent --
 *	mathematically wrong, biased the posterior by treating N
 *	observations as one. The current shifting-only formulation is
 *	exact: posterior ~ prior * exp(logLik), as in textbook Bayes.)
 */
typedef struct
{
	double logLikRef;
} GmmUxHwArgs;

static double
gmmUxHwStatisticalModel(void * args, double theta)
{
	GmmUxHwArgs *   aa = (GmmUxHwArgs *) args;
	GmmParameters   params;
	double          logLik;
	double          sigma;

	params.mu1      = theta;
	params.mu2      = 2.0;
	params.sigma1   = 2.0;
	params.sigma2   = 2.0;
	params.theta    = 0.5;

	logLik  = gmmLogLikelihood(&params);
	sigma   = posteriorDBLogLikToShimSigma(logLik, aa->logLikRef);

	return UxHwDoubleGaussDist(0.0, sigma);
}

void
posteriorDBRunGmmUxHw(PosteriorDBBenchmarkResult * result)
{
	GmmUxHwArgs     args;
	GmmParameters   probeAtPriorMean;
	double          prior;
	double          posterior;
	size_t          pi;

	result->parameterCount      = kGmmNumParameters;
	result->parameterNames[0]   = "mu1";
	result->parameterNames[1]   = "mu2";
	result->parameterNames[2]   = "sigma1";
	result->parameterNames[3]   = "sigma2";
	result->parameterNames[4]   = "theta";

	probeAtPriorMean.mu1    = 0.0;
	probeAtPriorMean.mu2    = 2.0;
	probeAtPriorMean.sigma1 = 2.0;
	probeAtPriorMean.sigma2 = 2.0;
	probeAtPriorMean.theta  = 0.5;
	args.logLikRef          = gmmLogLikelihood(&probeAtPriorMean);

	prior = UxHwDoubleGaussDist(0.0, kGmmPriorSdMu);

	posterior = UxHwDoubleBayesLaplace(
		gmmUxHwStatisticalModel,
		&args,
		prior,
		0.0,
		1
	);

	result->primaryOutput   = posterior;
	result->means[0]        = UxHwDoubleNthMoment(posterior, 1);
	result->variances[0]    = UxHwDoubleNthMoment(posterior, 2);
	result->mins[0]         = UxHwDoubleSupportMin(posterior);
	result->maxes[0]        = UxHwDoubleSupportMax(posterior);

	for (pi = 1; pi < result->parameterCount; pi++)
	{
		result->means[pi]       = 0.0;
		result->variances[pi]   = 0.0;
		result->mins[pi]        = 0.0;
		result->maxes[pi]       = 0.0;
	}

	return;
}
