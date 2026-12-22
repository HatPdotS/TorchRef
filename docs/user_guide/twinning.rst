Twinning
========

TorchRef refines against data from a two-domain merohedral or pseudo-merohedral twin:
two lattices that coincide, related by a twin law ``T``, each diffracting with its own
volume fraction. The observed intensity of a reflection is then

.. math::

   I_{obs}(h) = (1 - a)\, I(h) + a\, I(T h), \qquad 0 \le a \le 0.5,

the mixture of **intensities**, not of amplitudes: the domains scatter incoherently.

Running a twinned refinement
----------------------------

.. code-block:: bash

   torchref.refine -m model.pdb -sf data.mtz -o out \
       --twin-law -h,-k,l --refine-twin-fraction

``--twin-law`` takes the law in reciprocal-space notation (``h,-k,-h-l``,
``-h,-k,l``, …), written as it stands even when it starts with ``-``. It must be an
integer involution with determinant ±1; anything else is refused, including laws that
are fractional in the data's setting. A law that maps every reflection onto a symmetry
equivalent of itself (``h,k,l``, or an operator of the crystal's own Laue group) is
refused too: it mixes nothing. So is one that does not map the Laue group onto itself
(``k,h,-l`` in a monoclinic cell). ``--twin-fraction`` fixes ``a``, or gives its
start value with ``--refine-twin-fraction``. Without ``--xray-mode`` the mode becomes
``ml_i_twin``, which needs intensities.

From Python:

.. code-block:: python

   from torchref import LBFGSRefinement

   refinement = LBFGSRefinement(data_file="data.mtz", pdb="model.pdb",
                                target_mode="ml_i_twin", twin_law="-h,-k,l",
                                refine_twin_fraction=True)
   refinement.refine(macro_cycles=5)
   print(refinement.twin_fraction, refinement.get_rfactor())

``Refinement.set_twin`` does the same on a refinement that already exists: it replaces the
scaler by a new :class:`~torchref.scaling.twin.TwinScaler` and fits its scale. The scaler
holds the twin law, fixed when it is built, and the fraction;
``refinement.twin_fraction`` reads it from there.

``--with-rigid-body`` keeps the twin at every resolution cutoff. At 6 Å and below it uses the
refinement's own X-ray mode in place of ``ml``, which cannot be twinned.

Where twinning lives
--------------------

Twinning is part of the observation model, after each domain's scale, anisotropy and
bulk solvent and before any likelihood, so it lives in the scaler.
:class:`~torchref.scaling.twin.TwinScaler` (and
:class:`~torchref.scaling.twin.CollectionTwinScaler` for ``torchref.difference-refine``)
applies the mixture as the last step of its forward pass. Its output stays complex: the
modulus is the root of the mixed intensity, the phase that of the first domain, which
maps and written MTZ files use. Every consumer of the scaled model therefore sees the
twinned prediction: the losses, the R-factors, the scale fit. Reflections whose mate was
not measured cannot be predicted and are masked (``masks["twin_mate"]``).

Bulk solvent enters each domain's amplitude before the mixture, as it must. Terms that
depend on resolution only commute with the mixture for merohedral laws (``|Th| = |h|``);
the anisotropic scale does too when ``T U T^T = U``, which holds for every merohedral
twin in the uniaxial systems and in cubic. For a pseudo-merohedral law the mate's term
carries the scale evaluated at ``T h``, which treats the anisotropy as intrinsic to each
domain.

Which targets can be twinned
----------------------------

A Gaussian or least-squares likelihood predicts only a mean, so ``nll``, ``ls``,
``ls_wunit_k1`` and ``nll_i`` (and the collection ``difference`` and ``difference_i``
rows) are valid with the twinned prediction as they stand. A Rice likelihood describes
one untwinned structure factor: with model error the twinned true intensity
:math:`(1-a)J_1 + aJ_2` is no longer Rice-distributed. ``ml_i_twin`` (and the collection
``ml_twin`` channel) replace it by the single Rice with the same mean and variance,
computed per reflection from both domains' centres :math:`\alpha|F_{calc}|` at ``h``
and ``T h``, and evaluate ``ml_i`` (respectively Read MLF) on that. The match is exact at
``a = 0`` and without model error. Against the full two-domain likelihood its NLL
differs by a median of 0.01–0.05 per reflection, against 0.04–0.24 for a Rice about the
root of the mixed intensity. The other rows refuse a twin law.

Both :math:`\alpha` and the model-error variance are per domain: the free-set estimator
scores each candidate through the same match. A Rice fitted straight to twinned
amplitudes would find an error up to two times too small, which the match would then
reduce again. The measurement error belongs to the mixed observation and is never
averaged over the domains. Reflections the law maps onto their own equivalents carry one
structure factor in both domains and keep the untwinned likelihood.

The match takes the two domains' model errors as independent. Errors that ``h`` and
``T h`` share -- an unfitted scale or solvent model, both functions of resolution only --
do not average out in the mixture, and while they dominate, the matched variance is too
small. Refinement fits the twinned scale before the first target evaluation, so this
shows only when a target is evaluated against an unfitted scaler.

How the twin fraction is estimated
----------------------------------

With ``--refine-twin-fraction`` the fraction is **not** a parameter of the X-ray
target. Fitted through a target that has no model-error term, it is biased toward 0.5:
``I_calc(h)`` and ``I_calc(Th)`` carry independent errors, the mixture averages them, and
a larger ``a`` shrinks the predicted contrast to what an inaccurate model should predict.

Instead,
:func:`~torchref.refinement.model_error_estimation.twin_fraction.estimate_twin_fraction`
estimates ``a`` from the absolute work-set intensities against the scaler's untwinned
prediction, after the first scale fit and at every scale refresh. Each resolution shell
gets its own slope, intercept and residual variance, profiled out in closed form, and
the weights are uniform within a shell. ``torchref.difference-refine`` pools the dark
and light datasets.

When the data fit ``1 - a`` far better than ``a`` the estimate sets
``alternative_setting`` and logs a warning: the data are indexed in the other setting of
the twin law relative to the model. Reindex the reflections with the twin law. The
estimate is then meaningless and is not applied: the fraction in use is kept.

Free reflections and twinning
-----------------------------

Under a twin model a free reflection's prediction depends on its mate. If the mate is
in the working set, R-free is optimistic. Deposited free sets ignore twinning: on the
AlphaFold-start benchmark a median 93 % of free reflections had their mate in the
working set, and over the benchmark's structure–law pairs it raised the mean apparent
R-free gain of twin refinement from 0.005 to 0.025.

By default a twinned refinement therefore **closes** the free set: a work reflection
whose mate is free becomes free, and the number moved is logged. That roughly doubles
a random free set. The moved reflections were in the input's working set, so a model
already refined against that set carries memory of them into R-free; when that matters,
choose twin-aware flags before refining instead. ``--keep-free-set`` keeps the input
set as it is.

Comparing R-factors
-------------------

The R-factors of a twinned refinement are computed against the twinned prediction. For
a twinned crystal they are far lower than the untwinned R-factors of the same model, and
for any ``a > 0`` the mixture averages the two domains' model errors, so even a crystal
that is not twinned reports a lower R. The twinned R of one refinement against the
untwinned R of another therefore says nothing about which model is better. To compare
models, score both with the same twin-aware program and the same free set (for example
REFMAC with ``TWIN``). Scored that way on the AlphaFold-start benchmark, models refined
with ``ml_i_twin`` and with untwinned ``ml`` were equally good, also on the twinned
crystals: what twin refinement gives is correct statistics and R-factors for twinned
data, not a better model. The maps are not detwinned; see `Limitations`_.

``torchref.uniform-rfree --twin-law`` gives every twin pair of a new set one flag,
keeping the free fraction, and closes an inherited set.
``ReflectionData.generate_rfree_flags(twin_law=...)`` draws twin mates as one group,
as it already does for Bijvoet mates.

Time-resolved difference refinement
-----------------------------------

.. code-block:: bash

   torchref.difference-refine ... --difference-target difference_i \
       --twin-law k,h,-l --refine-twin-fraction

A timepoint's model is a coherent mixture of states (structure factors add within one
unit cell); the collection scaler squares it after scaling, and the twin mixture of the
two incoherent domains comes last. ``difference`` and ``difference_i`` may drive the
schedule under a twin; ``difference_sd`` and ``--two-moment`` cannot be twinned.

Limitations
-----------

* Two domains, one twin law.
* Friedel-merged data only.
* Laws that are fractional in the data's setting (some centred cells) are refused.
* **Maps are not detwinned.** ``F-obs`` is written as measured and ``F-model`` is the
  twinned amplitude :math:`|F_{tw}| = \sqrt{(1-a)|F(h)|^2 + a|F(Th)|^2}`, so the
  coefficients of ``refined.mtz`` (and of ``dark-sf.mtz`` and ``light-sf.mtz`` from
  ``torchref.difference-refine``) are

  .. math::

     \mathrm{FWT} = (2 F_{obs} - |F_{tw}|)\, e^{i\varphi(h)}, \qquad
     \mathrm{DELFWT} = (F_{obs} - |F_{tw}|)\, e^{i\varphi(h)},

  twinned amplitudes on the phases :math:`\varphi(h)` of the first domain's model.
  Both amplitudes are twinned alike, so ``DELFWT`` vanishes for a perfect model; for an
  imperfect one it mixes the errors at ``h`` and at ``Th``. A missing atom shows up
  weakened, at worst to about ``1 - a`` of its untwinned height, over noise from the
  mate. ``FWT`` is not an estimate of :math:`F(h)` even for a perfect model, where its
  amplitude is :math:`|F_{tw}|`: the first domain's structure is in the phases, and the
  mate's intensity adds noise that grows with ``a``. At ``a = 0.5`` the amplitudes at
  ``h`` and ``Th`` are equal. ``Map``, ``ModelFT.pick_waters`` and ``ModelFT.solvate``
  use the same amplitudes when given a twin scaler; without a scaler they fit an
  untwinned one.
* The difference map of ``torchref.difference-refine`` (``DELFWT``, ``dF``) and its
  extrapolated amplitudes (``FWT``, ``FEXT``) are likewise built from the twinned
  observed amplitudes. Its phases and ``Fc_dark`` come from a dark-only scale fit that
  knows nothing of the twin.
