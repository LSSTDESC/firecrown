# Firecrown Language

Terms used in Firecrown's tutorials, likelihood modeling, SACC data handling,
release compatibility, and scientific test expectations.

## 1. Scientific Concepts

### 1.1 Observables, Likelihoods, and Modeling

**Observable**:
Something whose measured value, or a statistical summary of its measurements, can be compared with a model prediction. For example, a supernova's apparent magnitude can be compared directly with a prediction, while weak-lensing shear can be compared through its angular power spectrum.

**Theoretical prediction**:
The value a specified model predicts for an observable or a statistical summary of one or more observables, at specified model parameter values.

**Likelihood**:
A function of the model parameters obtained by evaluating the probability mass or density of the fixed observed data under the model.

**Cosmological tracer**:
An observable used as a probe of the matter density distribution. The observable need not measure matter density directly: galaxy number density traces it through the clustering of galaxies, while weak-lensing shear and CMB lensing convergence probe matter along the line of sight.

What matters is which part of the observable the analysis uses as signal, not merely whether matter affects the measurement. In a weak-lensing analysis of galaxy shapes, the distortions caused by intervening matter are the signal; intrinsic shapes contribute shape noise and, when correlated, intrinsic alignments that must be accounted for. In an analysis of primordial CMB B-modes, the signal of interest is the polarization sourced by primordial gravitational waves, and the effect of lensing by intervening matter is a contaminant. The observed B-modes are therefore not being used as a cosmological tracer in that analysis. A lensing convergence map reconstructed from CMB polarization, by contrast, is a cosmological tracer when used to probe the matter distribution.

Not every observable serves as a cosmological tracer. For example, supernova apparent magnitudes used to infer the relation between distance and redshift do not serve this role.

**Systematic**:
An effect represented in a likelihood model because it changes the relation between the inferred observable and its idealized theoretical counterpart.
_Avoid_: modeling choice

**Modeling choice**:
A selected prescription or assumption used to predict an observable, such as assuming a cosmological constant or using the Limber approximation. A systematic is an effect, such as a shear calibration bias; choosing to represent that bias with one multiplicative parameter per redshift bin is a modeling choice.
_Avoid_: systematic

### 1.2 Galaxy Samples and Two-Point Measurements

**Lens sample**:
A galaxy population whose number density provides the galaxy density field in a two-point analysis, such as a galaxy clustering or galaxy-galaxy lensing analysis. The role does not by itself enforce redshift ordering.

**Source-galaxy sample**:
A galaxy population whose shapes provide a weak-lensing shear measurement. The role does not by itself enforce redshift ordering or imply a Firecrown `Source`.
_Avoid_: Source

**Harmonic space**:
The representation of a two-point measurement by multipole coordinate `ell`.

**Real space**:
The representation of a two-point measurement by angular-separation coordinate `theta`.
_Avoid_: configuration space, angular-correlation space

**Scale cut**:
An inclusive rule that selects two-point measurements by the statistic's native coordinate: `ell` in harmonic space or `theta` in real space. For windowed bandpowers, an observation may also be retained or removed according to window support.
_Avoid_: physical-distance cut

## 2. Firecrown Modeling Components

### 2.1 Gauss Family Likelihoods

**Gauss family likelihood**:
A likelihood based on the chi-squared discrepancy between a data vector and a theory vector, with their difference weighted by the inverse covariance. Examples include the multivariate Gaussian and Student's t likelihoods used in Firecrown.

**Statistic**:
A Firecrown model component representing an observable or a statistical summary of one or more observables, such as a supernova apparent magnitude, a binned cluster count, a binned cluster shear profile, or a two-point correlation. When configured for likelihood evaluation, a `Statistic` supplies its data vector, computes the corresponding theory vector in the same order, and carries the indices locating its entries in the covariance matrix. Because the covariance matrix belongs to the enclosing Gauss family likelihood rather than the `Statistic`, a `Statistic` is not independent of that likelihood, and multiple `Statistic` objects in the same likelihood are coupled through their shared covariance matrix and cross-covariances. Both the likelihood and its statistics are typically initialized from the same SACC object, whose data-point positions define those covariance indices.

**Data vector**:
The ordered observed or supplied values for the selected statistic entries.

**Theory vector**:
The ordered theoretical predictions corresponding one-for-one to the entries of a data vector.

### 2.2 Two-Point Modeling and Tracers

**Source**:
A Firecrown model component that defines the modeling recipe—calibration inputs, modeling choices, and systematics—for one projected observable in a two-point auto- or cross-correlation, producing one or more Firecrown `Tracer` objects (and an overall scale) for a `TwoPoint` statistic. A `Source` is distinct from both the physical population it describes (such as a galaxy sample) and the two-point data layout (angular coordinates, window functions, measured values, and covariance indices), and the same `Source` can be shared across multiple two-point statistics. Each `Source` carries a single name that prefixes its parameters and links it to its inputs: in the direct SACC-reading workflow, that name identifies the SACC tracer from which any tracer-level calibration inputs are read and pairs with another `Source` name to locate two-point entries in the SACC file; in the dataclass and factory workflow, the `Source` is initialized directly from a projected-field descriptor (such as a `TomographicBin` or `CMBLensing`), which may come from SACC or be constructed without a SACC file.
_Avoid as names for this component_: source galaxy, galaxy sample

**Firecrown `Tracer`**:
A Firecrown wrapper around one CCL tracer, with a tracer component name and optional 3D-field, perturbation-theory, and halo-model information.
_Avoid_: SACC tracer, CCL tracer

**Tracer component name**:
The name of a contribution represented by a Firecrown `Tracer`, such as `shear`, `galaxies`, `magnification`, or `rsd`. It is distinct from a SACC tracer name.

**CCL tracer**:
A `pyccl.Tracer` describing the projection of a sky observable for use in angular spectra. It may contain one or more contributions that CCL combines linearly.
_Avoid_: Source, SACC tracer, Firecrown `Tracer`

**Projected field**:
Firecrown metadata derived from a SACC tracer for use in constructing a two-point `Source`. Examples include a `TomographicBin` and `CMBLensing`.
_Avoid_: SACC tracer, CCL tracer, Firecrown `Tracer`

**Tomographic bin**:
A named galaxy-bin descriptor containing a redshift grid, a redshift distribution (`dN/dz` or `n(z)`), and the measurement types available for that bin.
_Avoid_: inferred redshift distribution

## 3. SACC Data

**SACC tracer**:
A named data-side object in a SACC file that data points refer to and that may carry calibration or bin metadata, such as a redshift distribution, a map beam, survey information, or cluster-bin coordinates. A SACC tracer may also carry no attributes beyond its name. Unlike a cosmological tracer, a SACC tracer is a data-file identifier and metadata container rather than a physical probe of the matter density distribution; data for observables that are not cosmological tracers, such as supernova apparent magnitudes, can still be identified by a SACC tracer.
_Avoid_: cosmological tracer, CCL tracer, Firecrown `Tracer`

**SACC tracer name**:
The string identifying a SACC tracer. It is distinct from a tracer component name and does not identify a CCL tracer or Firecrown `Tracer`.

**SACC structural metadata**:
Descriptors of SACC tracer identities, bin combinations, data types, layouts, coordinates, and indices.
_Avoid_: metadata for SACC measurements or calibration

**SACC measurement**:
An extracted measured value sequence together with its structural metadata and covariance indices.

**SACC calibration**:
Redshift-distribution inputs attached to SACC tracers, such as sampled `dN/dz` values.

**SACC covariance**:
The covariance matrix associated with SACC measurement entries.

## 4. Software Engineering Concepts

### 4.1 Public API and Release Compatibility

**Public API path**:
A Firecrown import path with no underscore-prefixed module component and a non-underscored exported name. In a public module, every non-underscored accessible name is public, including names imported from elsewhere; names listed in that module's `__all__` are explicitly public, and removing one from `__all__` is a public change even if it remains directly accessible.

**Support line**:
The series of `vX.Y.Z` releases associated with the `vx_y_support` branch for fixed numeric major and minor versions `X` and `Y`.

**API policy verdict**:
The target-dependent interpretation of a completed static public API comparison: no detected breaking changes, informational breaking changes on `master`, or rejection of detected breaking changes on a support target. The verdict is distinct from whether analysis and reporting succeeded; missing analysis or reporting is not evidence of compatibility, and no detected breaks does not establish complete behavioral compatibility.

### 4.2 Dependency and Environment Guarantees

**Dependency manifest**:
The authoritative declaration of Firecrown's dependency requirements, from which its generated dependency lists are derived.

**Dependency-list consistency**:
Agreement between Firecrown's generated dependency lists and the dependency manifest. This is distinct from whether those requirements can currently be satisfied.

**Environment rebuildability**:
The ability to freshly resolve and install Firecrown's declared dependency environment using currently available packages. This establishes neither runtime compatibility with Firecrown nor agreement with previously locked versions.

**Lock compatibility**:
Agreement between locked package selections and the dependency requirements applicable to each supported environment. Compatible selections need not be newly resolved or use the newest available package versions.

**Dependency consistency**:
Agreement between dependency declarations and committed artifacts, encompassing dependency-list consistency, project dependency and Python-requirement agreement with the dependency manifest, lock compatibility across all supported environments, and reproducibility of validated constraints from committed locks. It establishes neither environment rebuildability nor Firecrown runtime compatibility.

**Validated constraints**:
Dependency constraints derived from committed locked package selections. Reproducibility means those constraints agree with regeneration from the committed locks; a derived version range does not imply that every version within it was runtime-tested.

**PR rebuild canary**:
An advisory, technically non-blocking sample of environment rebuildability for a pull request, using a fresh resolve and installation on Linux/Python 3.12, whose failures require author investigation and reviewer acceptance of unresolved risk before merge. Its result establishes neither rebuildability for other supported environments, Firecrown runtime compatibility, nor agreement with locked versions.

### 4.3 SACC Test Data

**SACC fixture expectation**:
A reference redshift distribution or angular spectrum retaining the inputs supplied to SACC, or copies of those inputs, for comparison with extracted results.

**Synthetic SACC observation**:
A supplied test value for a recognized SACC measurement type, such as an angular power spectrum, angular correlation, or windowed bandpower. It is not a survey measurement and need not be a theory prediction or a physically plausible realization; an unknown data-type label does not establish what the value represents.
