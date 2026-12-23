Target Functions
================

Target functions (loss functions) drive the refinement optimization. TorchRef
ships the standard ones and makes new ones cheap to add: subclass
:class:`~torchref.refinement.targets.base.Target`, write ``forward()``, and autograd
supplies the derivatives.

The base ``Target`` holds no model or refinement handle of its own. Each target
stores what it needs — a model, a
:class:`~torchref.io.datasets.reflection_data.ReflectionData`, or the refinement
— on ``self`` in its ``__init__``.

Targets are registered in a
:class:`~torchref.refinement.loss_state.LossState`, which owns the target
instances, their weights, and the metadata used for monitoring, and can be
grouped into composite targets for geometry and ADP restraints.

X-ray Targets
-------------

Selected by name. ``XRAY_TARGETS`` (in
``torchref.refinement.targets.xray._specs``) is the single table behind both
:func:`~torchref.refinement.targets.xray.factory.create_xray_target` and
``torchref.refine --help``. The authoritative list is ``torchref.refine --help``,
which is generated from that table; the notes below describe the rows but are
maintained by hand, so run ``--help`` if the two disagree.

Every row shares one forward model — the scaled complex :math:`F_{calc}` — and
declares which measured column it compares against (``spec.observable``).

**Amplitude rows** compare :math:`F_{obs}` against :math:`|F_{calc}|`:

- ``ml`` — **default**. Read MLF: variance :math:`\epsilon\beta`, conditional
  mean :math:`\alpha|F_{calc}|`, with a cross-validated per-shell Luzzati
  :math:`\sigma_A`.
- ``ml_noalpha`` — as ``ml`` with the Luzzati mean coupling fixed at 1.
- ``ml_full`` — full-form MLF: marginalises the unknown error-free amplitude
  instead of inflating the variance. Roughly 4× the cost.
  On float32 it runs a fused kernel on CUDA, on MPS and, with
  ``torchref-kernels``, on the CPU; elsewhere the slower PyTorch form runs.
- ``nll_beta`` — Gaussian amplitude NLL on ``ml``'s model-error variance, i.e.
  the large-signal limit of ``ml``. Diagnostic: isolates the variance model from
  the likelihood shape.
- ``nll`` — Gaussian amplitude NLL weighted by the experimental sigma only. No
  model-error term, so it does **not** control overfitting.
- ``ls`` — least squares, unit weights; the scaler owns the overall scale.
- ``ls_wunit_k1`` — Phenix-style least squares: unit weights and a single global
  scale recomputed every gradient call, bypassing the scaler.

``ml``, ``ml_noalpha``, ``ml_full``, ``nll_beta``, ``ml_i`` and ``ml_i_twin`` estimate
:math:`\sigma_A` on the free reflections and raise when the data have none; ``nll``,
``nll_i`` and the ``ls`` rows need no free set.

**Intensity rows** compare :math:`I_{obs}` against :math:`|F_{calc}|^2`:

- ``nll_i`` — Gaussian NLL on the observed intensities, weighted by
  :math:`\sigma(I)`. As ``nll``, but skips the French–Wilson conversion.
- ``ml_i`` — intensity ML (MLI): the model error is the Rice density of ``ml_full``,
  at variance :math:`\epsilon\beta_{model}` about :math:`\alpha|F_{calc}|`, and the
  measurement error is a Gaussian on :math:`I_{obs}`. The unknown error-free
  amplitude :math:`t` is integrated out against :math:`t^2`,

  .. math::

     p(I_{obs} \mid F_{calc}) = \int_0^\infty p_{model}(t)\,
         \mathcal{N}(I_{obs};\, t^2,\, \sigma_I)\, dt,

  by quadrature for both parities. It is the one intensity row with a model-error
  term, so the one that controls overfitting. It costs more than ``ml_full``, and
  runs on the same fused kernels.
- ``ml_i_twin`` — ``ml_i`` for a two-domain twin (:doc:`twinning`). The twinned true
  intensity :math:`(1-a)J_1 + aJ_2`, each domain Rice about its own
  :math:`\alpha|F_{calc}|`, is replaced by the single Rice with its mean and variance,
  and ``ml_i`` is evaluated on that, at ``ml_i``'s cost. Needs a twin law.

The fused kernels return first derivatives only: a ``create_graph=True`` backward
through ``ml_full``, ``ml_i`` or ``ml_i_twin`` raises. Evaluate the loss under
``torchref.utils.use_portable()`` for a Hessian.

Use an intensity row when the signal lives in the *quadratic* part of the data —
a population variance, an activation second moment. :math:`F_{obs}` on a merged
dataset is a French–Wilson posterior rather than a measurement: it is strictly
positive, so it reshapes the weak tail and erases negative intensities, which is
precisely the information such a signal is carried by.

The axis is deliberately not square. ``ml``, ``ml_noalpha`` and ``nll_beta`` have no
intensity counterpart, because Rice and the folded normal are distributions *of an
amplitude*; an intensity enters only once the measurement error is integrated
against that amplitude, which is what ``ml_i`` does and why its amplitude twin is
``ml_full``. R-factors are reported on amplitudes for every row regardless, so they
stay comparable across the whole table. Intensity rows are not admissible as
``--scale-target``, which fails closed on them.

Collection X-ray Targets
------------------------

The multi-dataset analogues, for time-resolved and difference refinement. Same
taxonomy shape as above — ``COLLECTION_XRAY_TARGETS`` in
``torchref.refinement.targets.collection._specs``, one class per row, the
observable declared per row — and the same ``_loss_inputs`` / ``_per_refl`` seam,
batched over ``(n_datasets, n_hkl)`` on the collection's common HKL grid.

- ``difference`` — Gaussian on each dataset's **amplitude** difference from the
  collection mean, with the dataset/mean covariance propagated. The primary
  optimization driver for difference refinement.
- ``difference_i`` — the same on **intensities**. The entire class is one
  ``observable`` declaration: the difference-from-mean algebra does not care what
  the observable is.
- ``difference_sd`` — the ``difference`` Gaussian centred on
  :math:`\alpha\,\Delta F_{calc}` with variance
  :math:`\beta_{model} + \sigma_{\Delta}^2`, where :math:`\alpha` and the unexplained
  difference power :math:`\beta_{model}` come from one maximum-likelihood fit of the
  observed differences on the free set, with no resolution shells
  (:func:`~torchref.refinement.model_error_estimation.difference_power.fit_difference_power`):
  :math:`\alpha` is a smooth function of resolution and the unexplained power carries an
  :math:`F_{dark}^{\gamma}` dependence with one fitted :math:`\gamma`. A
  poor light model inflates the variance where it fails instead of pulling the
  coordinates toward noise. Select it with
  ``torchref.difference-refine --difference-target difference_sd``.
- ``two_moment`` — merged **intensities** as
  :math:`|F(\bar\alpha)|^2 + \sigma_\alpha^2 |\Delta F|^2`, accounting for
  crystal-to-crystal spread in activation.
- ``ml`` — Read MLF per dataset at one shared Luzzati :math:`\beta`, fitted on
  the pooled free reflections of every data–model pair. The **absolute** channel:
  with K free base models a purely relative loss leaves the overall level
  unconstrained.

Both difference rows are offered rather than one being chosen. Amplitudes keep the
loss in the same space as the output DED map coefficients; intensities avoid the
French–Wilson posterior reshaping the weak tail a small difference lives in. Which
wins is a property of a dataset's signal-to-noise.

Geometry Targets
----------------

Bond, angle, torsion, planarity, chirality, non-bonded (VDW), and Ramachandran,
combined by :class:`~torchref.refinement.targets.combined.TotalGeometryTarget`.
Ramachandran is off by default — give it a non-zero weight to enable it. Set any
component's weight to 0 to disable it. See :doc:`restraints` for the functional
forms.

ADP Targets
-----------

:class:`~torchref.refinement.targets.combined.TotalADPTarget` combines three components.
``locality`` works in ``log B`` (B is positive and right-skewed, so log B is the
natural scale); ``simu`` restrains the raw ΔB of bonded atoms; ``sigd`` is a
prior on the B distribution:

- ``simu`` (:class:`~torchref.refinement.targets.adp.similarity.ADPSimilarityTarget`) — bonded atoms should have similar B.
- ``locality`` (:class:`~torchref.refinement.targets.adp.locality.ADPLocalityTarget`) — K-NN spatial smoothness with
  distance-scaled sigma.
- ``sigd`` (:class:`~torchref.refinement.targets.adp.sigd.ADPSigdTarget`) — shifted
  inverse-gamma prior on the B distribution (Masmaliyeva & Murshudov 2019); it
  restrains the shape of the distribution, never the overall B level.

The node-field ADP modes (``adp_mode="field"`` / ``"field_aniso"``) register
``sigd``, ``node_load`` and ``node_smoothness`` instead.

:class:`~torchref.refinement.targets.adp.rigid_bond.RigidBondTarget` (``adp/delu``, the DELU rigid-bond restraint) exists but
is not part of ``TotalADPTarget``; register it yourself if you want it.

Statistics
----------

Every target implements ``stats()``, returning a dict of metrics collected during
refinement for monitoring and logging:

.. code-block:: python

   xray_stats = xray_target.stats()
   print(xray_stats["rwork"].value, xray_stats["rfree"].value)

   # Composite targets nest by component name
   geom_stats = geom_target.stats()
   print(geom_stats["bond"]["rms_z"].value)

The values are :class:`~torchref.utils.stats.StatEntry` wrappers carrying a
verbosity level, not floats. ``__repr__`` prints the bare value, so a print looks
right while arithmetic on the entry fails — take ``.value``.

Using Targets
-------------

.. code-block:: python

   from torchref import Scaler
   from torchref.refinement.targets import (
       create_xray_target,
       TotalGeometryTarget,
       TotalADPTarget,
   )

   scaler = Scaler(model, data)
   scaler.initialize()       # without a scaler the target scores unscaled F_calc
   xray_target = create_xray_target(data, model, scaler=scaler, mode='ml')
   geom_target = TotalGeometryTarget(model)
   adp_target = TotalADPTarget(model)

   xray_loss = xray_target()
   geom_loss = geom_target()
   adp_loss = adp_target()

Custom Targets
--------------

.. code-block:: python

   import torch
   from torchref.refinement.targets import Target

   class EntropyRegularization(Target):
       """Entropy regularization for B-factors."""
       name = 'entropy_reg'

       def __init__(self, model):
           super().__init__()
           self.model = model          # keep your own handle

       def forward(self):
           b_factors = self.model.adp()      # not model.b(), which does not exist
           return -torch.sum(b_factors * torch.log(b_factors + 1e-8))

You define only the forward pass; autograd handles the rest. See
:doc:`../quickstart` for a runnable version registered against a ``LossState``.

LossState
---------

:class:`~torchref.refinement.loss_state.LossState` tracks the active targets and
their weights, and supplies the information used for weight calculation. Beyond
``register_target`` / ``set_weight`` / ``aggregate`` (see :doc:`../quickstart`),
its value is driving an optimizer: ``run`` handles the closure, prunes loss
evaluations, and tracks what needs recomputing between line-search steps.

.. code-block:: python

    from torch.optim import LBFGS

    state = refinement.complete_loss_state()
    optimizer = LBFGS(refinement.model.parameters(), lr=1.0, max_iter=100)
    state.run(optimizer, nsteps=1)       # equivalent to state.step(optimizer)

Observed-dataset scaling target
-------------------------------

``DatasetScalingTarget`` profiles a shared amplitude consensus over the work
observations prepared by ``DatasetScaler``. Each residual is weighted by its
propagated measurement variance, with gradients through log-scale centering,
anisotropy, uncertainty propagation and the consensus. ``DatasetCollection.scale``
uses this target through ``LossState``; it is independent of structural-model and
model-to-data scaling targets. See :doc:`scaling` for ownership and data access.
