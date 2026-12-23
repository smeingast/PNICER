<h1 align="center">PNICER</h1>

<p align="center"><i>Extinction estimates and maps from photometric catalogs.</i></p>

<p align="center">
  <a href="https://github.com/smeingast/PNICER/actions/workflows/ci.yml"><img src="https://github.com/smeingast/PNICER/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org"><img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="Python 3.12+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-green" alt="License"></a>
  <a href="https://ui.adsabs.harvard.edu/abs/2017A%26A...601A.137M/abstract"><img src="https://img.shields.io/badge/A%26A-2017%2C%20601%2C%20A137-orange" alt="Paper"></a>
</p>

![Orion A extinction map](assets/orion.png)

Interstellar dust dims and reddens the light of every star behind it. PNICER measures this extinction from photometric catalogs: each source receives a probability density for its line-of-sight extinction, and the individual measurements are subsequently combined into smooth extinction maps. The only calibration input is an extinction-free control field; the method neither requires a prior on the column-density distribution nor makes assumptions on the composition of the background population.

> [!IMPORTANT]
> This repository is linked from the published paper [Meingast, Lombardi & Alves (2017), A&A 601, A137](https://ui.adsabs.harvard.edu/abs/2017A%26A...601A.137M/abstract), for which PNICER was originally developed. If you are looking for the software exactly as described and used in that paper, install the [v1.0 release](https://github.com/smeingast/PNICER/releases/tag/v1.0), which preserves the original implementation unchanged. The version on this branch (2.x) is an updated package that follows the same philosophy, namely probabilistic, purely data-driven extinction measurements calibrated on a control field, but replaces the internals and the API and improves on the original in accuracy, speed, and reliability (see [Method](#method) and [Verification](#verification)).

## Key features

- Each source receives a full posterior probability density for its extinction in the form of an analytic Gaussian mixture, which can be collapsed to a point estimate with an associated uncertainty where required.
- The intrinsic color distribution of the control field is fitted with extreme deconvolution (Bovy et al. 2011), which removes the photometric errors of the control field itself from the calibration. For a single mixture component, the test suite verifies on simulated fields that the reported uncertainties agree with the actual scatter to within 2%.
- Extinction alters the observable background population, as intrinsically faint galaxies drop out of a magnitude-limited catalog long before stars do. The adaptive correction following Lombardi (2018) models this selection effect; in simulations with known ground truth, the remaining bias amounts to less than 0.02 mag at A_K = 2 mag, where the classic estimators deviate by on the order of 0.1 mag.
- Missing photometry is treated exactly by means of projection matrices, and two observed passbands are sufficient for an estimate.
- The NICER technique (Lombardi & Alves 2001) and the NICEST correction for extinction maps (Lombardi 2009) are provided within the same interface.
- The implementation builds on numpy, scipy, astropy, and scikit-learn (for the starting values of the fit), processes on the order of one million sources per second on a laptop, and is fully reproducible when supplied with a random seed. In the absence of any multiprocessing, PNICER also runs on Windows.

## Quick start

```python
from pnicer import Photometry

bands = {"J": ("Jmag", "e_Jmag"), "H": ("Hmag", "e_Hmag"), "Ks": ("Kmag", "e_Kmag")}
extinction = {"J": 2.5, "H": 1.55, "Ks": 1.0}  # A_band / A_Ks

science = Photometry.from_fits(
    "orion.fits",
    bands=bands,
    extinction=extinction,
    lon="GLON",
    lat="GLAT",
    frame="galactic",
)
control = Photometry.from_fits(
    "control.fits",
    bands=bands,
    extinction=extinction,
    lon="GLON",
    lat="GLAT",
    frame="galactic",
)

# Fit the intrinsic color model once, then reuse it
model = control.fit_intrinsic_colors(random_state=0)

# Extinction posteriors for every source, with the adaptive population correction
posterior = science.pnicer(model, adaptive=True)

# Point estimates, then a smoothed map written to FITS
catalog = posterior.discretize()
emap = catalog.build_map(bandwidth=5 / 60, metric="gaussian", use_fwhm=True)
emap.save("orion_ak.fits")
emap.plot()

# The classic NICER estimator, same interface
nicer = science.nicer(control)
```

The extinction map displayed at the top of this page is built from the bundled 2MASS demonstration data:

```python
from pnicer.demo import orion

orion()
```

## Advanced usage

Beyond the basic pipeline, the example below demonstrates model selection and persistence, direct access to the posterior densities, outlier identification through the model evidence, manually supplied completeness functions for the adaptive correction, science fields of another depth, a noise-free calibration of NICER, and the available map variants.

```python
import numpy as np
from pnicer import IntrinsicColorModel
from pnicer.completeness import CompletenessModel
from pnicer.demo import load_control, load_orion

science, control = load_orion(), load_control()

# Select the number of mixture components via the Bayesian information
# criterion instead of the fixed default, then store the model for reuse
model = control.fit_intrinsic_colors(
    n_components="bic", max_components=6, random_state=0
)
model.save("intrinsic_colors.npz")
model = IntrinsicColorModel.load("intrinsic_colors.npz")

# The posteriors are analytic Gaussian mixtures; evaluate the densities on
# an arbitrary extinction grid, for instance for plotting or resampling
posterior = science.pnicer(model)
a_grid = np.linspace(-1, 3, 401)
pdfs = posterior.pdf(a_grid)  # shape (n_sources, 401)

# The log-evidence identifies sources that are poorly described by the
# control field, such as young stellar objects. Evidence values are only
# comparable among sources sharing one missingness pattern.
complete = posterior.pattern_dim == 2
threshold = np.nanpercentile(posterior.log_evidence[complete], 1)
outliers = complete & (posterior.log_evidence < threshold)

# When the survey completeness is known, supply it directly instead of
# fitting it to the control-field number counts. The fit finds a local
# optimum; n_init repeats the random initialization
completeness = CompletenessModel.from_parameters(
    band_names=("J", "H", "Ks"),
    m50=np.array([16.9, 16.2, 15.7]),  # 50% completeness limits (mag)
    width=np.array([0.3, 0.4, 0.55]),
)
model = control.fit_intrinsic_colors(
    random_state=0, completeness=completeness, n_init=5
)
posterior = science.pnicer(model, adaptive=True)

# The science field is assumed to be as deep as the control field. If it is
# not, supply its completeness as well
shallow = CompletenessModel.from_parameters(
    band_names=("J", "H", "Ks"),
    m50=np.array([16.4, 15.7, 15.2]),
    width=np.array([0.3, 0.4, 0.55]),
)
posterior_shallow = science.pnicer(model, adaptive=True, science_completeness=shallow)

# NICER with the photometric errors of the control field removed from the
# scatter of its colors
nicer = science.nicer(control, control_method="deconvolved")

# Maps support several smoothing metrics as well as the NICEST correction
# for unresolved substructure and foreground contamination
catalog = posterior.discretize()
nicest = catalog.build_map(
    bandwidth=5 / 60, metric="gaussian", use_fwhm=True, nicest=True, alpha=1 / 3
)
median = catalog.build_map(bandwidth=5 / 60, metric="median")

# Outliers beyond 3 sigma are clipped in each pixel by default. The threshold
# and the side can be chosen, and clip=None switches the clipping off
clipped = catalog.build_map(
    bandwidth=5 / 60, nicest=True, clip_sigma=4, clip_side="low"
)

# Maps can be evaluated on the pixels of an existing image, given by its FITS
# header or WCS
matched = catalog.build_map(bandwidth=10 / 60, header=nicest.map_header)
density = matched.map_density  # sources per square degree
n_effective = matched.map_neff  # effective number of sources

# Maps are saved as FITS files and can be read back with
# ExtinctionMap.from_fits; catalogs export to astropy tables
nicest.save("orion_ak_nicest.fits")
table = catalog.to_table()
```

## Installation

```bash
pip install git+https://github.com/smeingast/PNICER.git
```

Python 3.12 or newer is required; numpy, scipy, astropy, and scikit-learn are installed automatically. Plotting requires the optional extra: `pip install "pnicer[plot] @ git+https://github.com/smeingast/PNICER.git"`.

## Method

Extinction measurements from photometry rest on the color excess: dust reddens the observed colors of a background source along a known reddening vector, and the displacement from the intrinsic colors measures the extinction. The intrinsic colors of an individual source are unknown, but their distribution can be measured in a nearby extinction-free control field. PNICER turns this into a fully probabilistic estimate in two steps.

In the first step, the intrinsic color distribution of the control field is modeled as a Gaussian mixture in the full color space. The fit uses extreme deconvolution ([Bovy et al. 2011](https://ui.adsabs.harvard.edu/abs/2011AnApS...5.1657B/abstract)), an expectation-maximization algorithm that treats every source with its individual error covariance, so the resulting mixture describes the error-free distribution rather than the observed, noise-broadened one. Sources with incomplete photometry still contribute through per-pattern projection matrices. The number of mixture components is either fixed (five by default, following Lombardi 2018) or selected with the Bayesian information criterion.

In the second step, each science source receives its extinction posterior in closed form, following [Lombardi (2018)](https://ui.adsabs.harvard.edu/abs/2018A%26A...615A.174L/abstract): given the observed colors, their error covariance, and the reddening vector, every mixture component contributes one Gaussian in extinction, with analytically computed mean, width, and amplitude. No fitting, sampling, or gridding takes place per source, which is why the inference runs at about one million sources per second. The accompanying model evidence measures how well a source is described by the control field and can be used to identify objects with peculiar colors. The classic NICER estimator corresponds exactly to the single-component limit of this formalism, a property the test suite verifies to machine precision. The results of the original implementation are likewise reproduced to machine precision for sources with complete photometry, provided that the control field is used as in that implementation, which included magnitudes without a valid error. To this end, all errors of the control field are replaced by a valid placeholder such as 1 mag. Sources with missing bands differ from it by design, since these bands are projected out instead of being assigned large errors; in the demonstration data, the difference is below 0.001 mag for 99% of these sources and reaches 0.19 mag for a source with an error of 10 mag. By default, NICER uses the observed scatter of the control-field colors, which contains the photometric errors. `control_method="deconvolved"` removes these errors and thereby yields calibrated variances.

A control field only constrains combinations of colors that it measures together. Science sources therefore receive an estimate from PNICER and from the deconvolved NICER only if at least one control source was observed in all of their bands. All others are set to NaN, and a warning states which band combinations are concerned. This rule is deliberately conservative. A single Gaussian could in principle be constrained by control sources measured in pairs of bands alone, whereas a mixture could not, because the pairs do not reveal which of its components belong together. The rule tests which combinations are measured and does not consider how many control sources measure them.

The optional adaptive correction addresses a selection effect that the two steps above ignore: extinction pushes intrinsically faint sources beyond the detection limit, so the population observed behind a cloud differs from the control field, with galaxies disappearing first. PNICER fits completeness functions to the control-field number counts (or accepts them as survey parameters), derives extinction-dependent mixture weights from the survival probability of each control-field source, and applies them inside the posterior. The result is again a Gaussian mixture, in which each component has the weight, mean, and variance of its extinction-weighted counterpart, computed by Gauss-Hermite quadrature. This approximates the density well as long as the weights change slowly over the width of a component; `IntrinsicColorModel.posterior_grid` evaluates the density itself on an extinction grid. Weights inside the posterior deviate deliberately from the iterative scheme proposed in Lombardi (2018, Sect. 2.6), which in our injection tests develops a bias of up to 0.08 mag for weakly constrained sources; the published scheme remains available as an option and requires a uniformly spaced extinction grid. The mixture weights are conditioned on the detection pattern of each source: a source detected only in H and Ks stems from the population that survives in these two bands, so its weights derive from control-field sources observed in H and Ks, with survival evaluated in these bands alone. The non-detection in the remaining bands is not used as information, so sources with incomplete photometry remain biased at low extinction. The population dims according to the extinction law of the science field. If the depths of the two fields differ, a separate completeness model for the science field (`science_completeness`) transfers the control population to the depth of the science field; this works reliably only as long as the control field is not much shallower.

Extinction maps follow the well-established NICER approach: the discretized estimates are smoothed onto a WCS grid with a spatial kernel and inverse-variance weighting, with Gaussian, Epanechnikov, triangular, uniform, average, and median metrics available. The NICEST correction ([Lombardi 2009](https://ui.adsabs.harvard.edu/abs/2009A%26A...493..735L/abstract)) counteracts the bias from unresolved substructure and foreground contamination; its map variance follows from first-order error propagation of the full estimator and reduces to the NICER variance in the limit of a vanishing correction. The slope alpha refers to the number counts of the band whose extinction coefficient is given as `nicest_k`, by default the reference band. Outliers are clipped before the NICEST weighting; since the correction relies on the rare sources at high extinction, the clipping can be limited to the low side or switched off (`clip`, `clip_sigma`, `clip_side`). By default, the pixel grid is derived from the catalog; with `header`, the map is evaluated on the pixels of an existing image.

Map products carry extinction, variance, and source count planes. In addition, `map_density` holds the observed number of sources per square degree, and `map_neff` the effective number of sources given their final weights. The plane `map_rho` is the sum of the spatial weights with the normalization of earlier versions and is not a surface density. For the median metric, the variance is the large-sample value for independent sources with Gaussian scatter, estimated from their median absolute deviation. Averaged over many pixels, this estimate is about 1.7 times too large for two sources and accurate to about 10% from five sources on; in a single pixel with few sources, it is very uncertain. The primary header of a saved map records the settings: `BWIDTH` is the width of the kernel in degrees, which is the standard deviation for the Gaussian metric, also if the bandwidth was given as FWHM. The pixel size is part of the WCS.

Missing measurements are encoded as NaN throughout, and a source requires at least one observed color for an estimate. Masked table entries as well as magnitudes with a missing, non-positive, or unphysically large error (above 1000 mag) count as missing. Direct color-space input without magnitudes is supported through `pnicer.Colors`. The adaptive correction requires a control field with band magnitudes, as the completeness functions are defined in magnitude space. Science data given as colors can be combined with such a control field, but their detected bands are unknown: all sources then share the population weights of the entire control field, evaluated for its extinction law.

## Verification

The test suite (347 tests) scrutinizes the mathematics rather than only the plumbing:

| Claim | Checked against |
| --- | --- |
| Posterior math is exact (without the adaptive correction) | Brute-force numerical integration, random configs & missing-band patterns |
| Deconvolution is correct | Bovy's reference C implementation (`extreme_deconvolution`) |
| NICER is NICER | Legacy v1.0 outputs (machine precision for sources with complete photometry and the control field used as in v1.0) *and* the K=1 limit of the Bayesian machinery (~2e-15) |
| NICER variances are calibrated | Simulated fields: pull scatter of 1 within 2% with the deconvolved control field |
| Maps add up | Independent per-pixel brute force, incl. the NICEST correction and rotated target grids in another frame; NICEST and median variances against finite differences and Monte Carlo; source densities against simulated uniform fields; frozen legacy maps |
| Adaptive correction works | Ground-truth injection tests: measured bias ≤ 0.02 mag at A_K = 1-2 (asserted < 0.05 mag), also for a science field 1 mag shallower than the control field (asserted < 0.02 mag for complete sources) |
| Only constrained estimates are given | Control fields lacking a band, or with bands measured for disjoint sources |

To run the suite from a clone: `pip install -e ".[dev]" && pytest`.

## Changes in 2.2

Version 2.2 is a fix release. Non-adaptive extinctions and Gaussian maps only differ from version 2.1 where one of the following points applies:

- Masked entries and measurements with errors above 1000 mag are missing. Previously, the values underneath the mask and placeholder errors such as 1e9 mag were used.
- Default NICER estimates change when the control field contains magnitudes without a valid error, such as detection limits. Previously, these magnitudes entered the mean and covariance of the intrinsic colors. In the Orion demonstration data, they make up 23% of the Ks magnitudes of the control field: extinctions change by 0.009 mag in the median and by at most 0.61 mag, and the median variance decreases from 0.065 to 0.050 mag². In maps with a resolution of 5 arcmin, the extinction changes by 0.008 mag in the median and by at most 0.22 mag, and with the NICEST correction by 0.02 mag and at most 1.3 mag. The previous results are recovered by replacing all errors of the control field by a valid placeholder such as 1 mag.
- `Photometry.from_fits` treats the null values of integer columns as missing and converts coordinates from the unit given in the file. Previously, null values were read as magnitudes, and the unit in the file was ignored.
- Science sources whose band combination is not covered by any control source are set to NaN, with a warning. This applies to PNICER and to the new option `control_method="deconvolved"` of NICER.
- Models saved with version 2.1 are subject to this rule as well. The detected bands and the band names are recovered from the file where possible; otherwise, a warning recommends fitting the model again.
- A control field that has bands of the science field at other positions raises an error, as do invalid completeness functions and floors, asymmetric or negative `color0_cov`, and unsuitable extinction grids: they must increase and, for the iterative adaptive correction, be uniformly spaced.
- In NICER, a color that the control field does not measure only affects the sources that use it, which are set to NaN. Previously, all estimates became NaN. The same applies to NaN in `color0` and `color0_cov`.
- The completeness fit ignores magnitudes without a valid error, and the adaptive weights follow the extinction law of the science field. In the Orion demonstration data, adaptive extinctions change by 0.001 mag in the median and by at most 0.013 mag.
- Maps with the Epanechnikov and triangular metrics only use sources within one bandwidth, beyond which the kernel is zero. Previously, more distant sources entered the source count and the clipping. The normalization of `map_rho` changes for these two metrics, by less than 0.1% for bandwidths above 10 arcmin, by up to 0.4% between 5 and 10 arcmin, by up to about 2% between 2 and 5 arcmin, and by more for narrower kernels.
- The variance of median maps is that of the median. Previously, this plane contained the median absolute deviation. The variance of average maps is NaN in pixels with sources of unknown variance.
- `nicest=True` raises an error for the average and median metrics, for which the correction was never applied.
- Pixels with a single source, or with identical values, are no longer lost at random. Fields wider than the projection permits raise an error instead of losing sources, and so do automatic grids with more than 2^31 pixels.
- Automatic map grids of fewer than about 20 pixels along an axis can have an additional row or column, since sources at the rim were previously outside the grid. The other pixels keep their positions; an axis with a single pixel is centered on the sources.
- FITS maps contain two more extensions (`DENSITY`, `NEFF`), and the version in the header card `PNICER`.
- Python 3.12 and current releases of the dependencies are required.

The new options `clip`, `clip_sigma`, `clip_side`, `header`, `science_completeness`, `control_method`, and `n_init` are described above; their defaults preserve the previous behavior apart from the changes listed here.

## Legacy

The original implementation, as described in and linked from the 2017 publication, remains available as the [v1.0 release](https://github.com/smeingast/PNICER/releases/tag/v1.0). Results obtained with it remain reproducible with the tagged version:

```bash
pip install git+https://github.com/smeingast/PNICER.git@v1.0
```

## Citation

If you make use of PNICER in your research, please cite [Meingast, Lombardi & Alves (2017)](https://ui.adsabs.harvard.edu/abs/2017A%26A...601A.137M/abstract), and for the version 2.0 methodology also [Lombardi (2018)](https://ui.adsabs.harvard.edu/abs/2018A%26A...615A.174L/abstract).

<details>
<summary>BibTeX entries</summary>

```bibtex
@ARTICLE{2017A&A...601A.137M,
       author = {{Meingast}, Stefan and {Lombardi}, Marco and {Alves}, Jo{\~a}o},
        title = "{Estimating extinction using unsupervised machine learning}",
      journal = {\aap},
         year = 2017,
        month = may,
       volume = {601},
          eid = {A137},
        pages = {A137},
          doi = {10.1051/0004-6361/201630032}
}

@ARTICLE{2018A&A...615A.174L,
       author = {{Lombardi}, Marco},
        title = "{Optimal extinction measurements. I. Single-object extinction inference}",
      journal = {\aap},
         year = 2018,
        month = aug,
       volume = {615},
          eid = {A174},
        pages = {A174},
          doi = {10.1051/0004-6361/201832769}
}
```

</details>
