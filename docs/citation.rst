Citation
========

If you use ``shesha-geometry``, please cite:

.. code-block:: bibtex

   @software{shesha2026,
     title = {Shesha: Self-Consistency Metrics for Representational Stability},
     author = {Raju, Prashant C.},
     year = {2026},
     howpublished = {Zenodo},
     doi = {10.5281/zenodo.18227453},
     url = {https://doi.org/10.5281/zenodo.18227453},
     copyright = {MIT License}
   }

   @article{raju2026geometric,
     title = {Geometric Stability: The Missing Axis of Representations},
     author = {Raju, Prashant C.},
     journal = {arXiv preprint arXiv:2601.09173},
     year = {2026}
   }

If you use the supervised variants (``supervised_alignment``, ``lda_stability``, ``variance_ratio``, ``class_separation_ratio``), please also cite:

.. code-block:: bibtex

   @inproceedings{raju2026canary,
     title = {The Geometric Canary: Predicting Steerability and Detecting Drift via Representational Stability},
     author = {Raju, Prashant C.},
     booktitle = {ICML Mechanistic Interpretability Workshop},
     year = {2026}
  } 

If you use the ``shesha.bio`` module, please also cite:

.. code-block:: bibtex

   @article{raju2026crispr,
     title = {Geometric coherence of single-cell {CRISPR} perturbations reveals regulatory architecture and predicts cellular stress},
     author = {Raju, Prashant C.},
     journal = {arXiv preprint arXiv:2604.16642},
     year = {2026}
   }

Established methods
-------------------

Shesha also implements methods introduced by other authors. If you use them,
please cite the original work.

Representational dissimilarity matrices and RSA (``compute_rdm``,
``rdm_similarity``, ``rdm_drift``, ``sim.rdm_similarity``):

.. code-block:: bibtex

   @article{Kriegeskorte2008,
     title = {Representational similarity analysis – connecting the branches of systems neuroscience},
     DOI = {10.3389/neuro.06.004.2008},
     journal = {Frontiers in Systems Neuroscience},
     author = {Kriegeskorte, Nikolaus and Mur, Marieke and Bandettini, Peter},
     ISSN = {1662-5137},
     year = {2008}
   }

Centered kernel alignment (``sim.cka``, ``sim.cka_linear``, ``sim.cka_debiased``):

.. code-block:: bibtex

   @inproceedings{Kornblith2019,
     title = {Similarity of Neural Network Representations Revisited},
     author = {Kornblith, Simon and Norouzi, Mohammad and Lee, Honglak and Hinton, Geoffrey},
     booktitle = {Proceedings of the 36th International Conference on Machine Learning},
     pages = {3519--3529},
     year = {2019},
     editor = {Chaudhuri, Kamalika and Salakhutdinov, Ruslan},
     volume = {97},
     series = {Proceedings of Machine Learning Research},
     month = {09--15 Jun},
     publisher = {PMLR},
     pdf = {http://proceedings.mlr.press/v97/kornblith19a/kornblith19a.pdf},
     url = {https://proceedings.mlr.press/v97/kornblith19a.html}
   }

Participation ratio (``participation_ratio``, ``spectral_profile``):

.. code-block:: bibtex

   @article{Gao2017,
     title = {A theory of multineuronal dimensionality, dynamics and measurement},
     url = {http://dx.doi.org/10.1101/214262},
     DOI = {10.1101/214262},
     publisher = {openRxiv},
     author = {Gao, Peiran and Trautmann, Eric and Yu, Byron and Santhanam, Gopal and Ryu, Stephen and Shenoy, Krishna and Ganguli, Surya},
     year = {2017},
     journal = {bioRxiv},
     month = nov
   }

Effective rank (``spectral_profile``):

.. code-block:: bibtex

   @inproceedings{Roy2007,
     author = {Roy, Olivier and Vetterli, Martin},
     booktitle = {2007 15th European Signal Processing Conference},
     title = {The effective rank: A measure of effective dimensionality},
     year = {2007},
     pages = {606-610}
   }

Haar-random orthogonal matrices (``rotation_profile``) and exact Monte Carlo permutation p-values (``feature_permutation_null``):

.. code-block:: bibtex

   @article{Mezzadri2007,
     title = {How to generate random matrices from the classical compact groups},
     author = {Mezzadri, Francesco},
     journal = {Notices of the American Mathematical Society},
     volume = {54},
     number = {5},
     pages = {592--604},
     year = {2007}
   }

   @article{Phipson2010,
     title = {Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn},
     author = {Phipson, Belinda and Smyth, Gordon K.},
     journal = {Statistical Applications in Genetics and Molecular Biology},
     volume = {9},
     number = {1},
     pages = {Article 39},
     year = {2010},
     doi = {10.2202/1544-6115.1585}
   }

Orthogonal Procrustes alignment and shape metrics (``procrustes_disparity``, ``sim.procrustes_similarity``, ``sim.procrustes_disparity``):

.. code-block:: bibtex

   @article{Schonemann1966,
     title = {A generalized solution of the orthogonal {Procrustes} problem},
     author = {Sch{\"o}nemann, Peter H.},
     journal = {Psychometrika},
     volume = {31},
     number = {1},
     pages = {1--10},
     year = {1966},
     doi = {10.1007/BF02289451}
   }

   @inproceedings{Williams2021,
     title = {Generalized Shape Metrics on Neural Representations},
     author = {Williams, Alex H. and Kunz, Erin and Kornblith, Simon and Linderman, Scott W.},
     booktitle = {Advances in Neural Information Processing Systems},
     volume = {34},
     pages = {4738--4750},
     year = {2021}
   }

DOI: `10.5281/zenodo.18227453 <https://doi.org/10.5281/zenodo.18227453>`_
