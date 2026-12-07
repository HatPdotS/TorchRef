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

   torchref.refine -m model.pdb -sf data.mtz -o out --xray-mode nll_i \
       --twin-law k,h,-l --refine-twin-fraction

``--twin-law`` takes the law in reciprocal-space notation (``h,-k,-h-l``,
``-h,-k,l``, …). It must be an integer involution with determinant ±1; anything else
is refused. ``--twin-fraction`` fixes ``a``, or gives its start value with
``--refine-twin-fraction``. The X-ray modes that support twinning are ``nll``,
``ls``, ``ls_wunit_k1`` and ``nll_i``. The intensity mode ``nll_i`` is the natural
choice, because the twin mixture is linear in intensity. The ``ml`` modes refuse a twin
law.

From Python:

.. code-block:: python

   from torchref import LBFGSRefinement

   refinement = LBFGSRefinement(data_file="data.mtz", pdb="model.pdb",
                                target_mode="nll_i")
   refinement.set_twin("k,h,-l", twin_fraction=0.1, refine_fraction=True)
   refinement.refine_everything()
   print(refinement.twin_fraction, refinement.get_rfactor())

``set_twin`` builds the twin-mate index, masks reflections whose mate was not measured
(``data.masks["twin_mate"]``), and passes the law to the X-ray targets and the scaler.
R-work and R-free are then computed from the twinned prediction, everywhere they are
reported.

Time-resolved difference refinement takes the same flags with
``--difference-target difference_twin_i``:

.. code-block:: bash

   torchref.difference-refine ... --difference-target difference_twin_i \
       --twin-law h,-k,-h-l --twin-fraction 0.35

How the twin fraction is estimated
----------------------------------

With ``--refine-twin-fraction`` the fraction is **not** a parameter of the X-ray
target. Fitting ``a`` through the target is biased toward 0.5 whenever the model is
imperfect: ``I_calc(h)`` and ``I_calc(Th)`` carry independent errors, the mixture
averages them, and a larger ``a`` shrinks the predicted contrast to what an inaccurate
model should predict. Against a light-minus-dark *difference*, the least accurate part
of any model, the bias is large (0.35 refined to about 0.41 on simulated data).

Instead,
:func:`~torchref.refinement.model_error_estimation.twin_fraction.estimate_twin_fraction`
estimates ``a`` from the absolute work-set intensities, before refinement and after
every scale refresh. Each resolution shell gets its own slope, intercept and residual
variance, profiled out in closed form, and the weights are uniform within a shell.
The slope and intercept absorb the model error that ``a`` would otherwise take on.
The per-shell variance keeps the lowest shell, whose solvent and scale errors are the
same for ``h`` and ``Th``, from dominating. Do not pass ``sigma`` weights unless the
model error is negligible: ``sigma(I)`` grows with the true intensity, and the weights
then reintroduce the bias.

Two diagnostics come with the estimate:

* ``alternative_setting`` is set (and logged as a warning) when the data fit ``1 - a``
  far better than ``a``. The data are then indexed in the other setting of the twin
  law relative to the model, a common outcome of resolving an indexing ambiguity
  against a different reference. Reindex the reflections with the twin law; the
  reported fraction is meaningless.
* ``shell_fractions`` gives the estimate per shell. A steady rise with resolution means
  the true intensities of twin mates are correlated (NCS close to the twin axis), and
  the high-resolution shells, where the model is poorest, read that as twinning. The
  overall estimate is then high and the low-resolution shells are closer to the truth.

Free reflections and twinning
-----------------------------

Under a twin model a free reflection's prediction depends on its mate. If the mate is
in the working set, R-free is optimistic, and TorchRef warns with the fraction of free
reflections affected. Use free flags that put both members of every twin pair in the
same set (a reflection is free if it or its mate is free).

Limitations
-----------

* Two domains, one twin law.
* The joint dark/light scaler fit of ``torchref.difference-refine`` does not include
  the twin; the targets and the fraction estimate do.
* Reflections whose mate was not measured are excluded from the X-ray target.
