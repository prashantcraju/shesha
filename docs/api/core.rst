Core API
========

.. automodule:: shesha.core
   :members:
   :undoc-members:
   :show-inheritance:

Unified interface
-----------------

.. autofunction:: shesha.shesha

Unsupervised metrics
--------------------

.. autofunction:: shesha.feature_split

Matched-replicate metrics are documented in :doc:`replicate`.

Deprecated
----------

.. autofunction:: shesha.sample_split
.. autofunction:: shesha.anchor_stability

Supervised metrics
------------------

.. autofunction:: shesha.variance_ratio
.. autofunction:: shesha.supervised_alignment
.. autofunction:: shesha.class_separation_ratio
.. autofunction:: shesha.lda_stability

Drift metrics
-------------

.. autofunction:: shesha.rdm_similarity
.. autofunction:: shesha.rdm_drift
.. autofunction:: shesha.procrustes_disparity

Dimensionality
--------------

.. autofunction:: shesha.participation_ratio

Utilities
---------

.. autofunction:: shesha.compute_rdm
