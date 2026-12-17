# data-science

Entity resolution and data cleaning on a messy customer database, plus clustering, classification and regression written from scratch in NumPy and a set of SQL analytics queries. Each piece is tested against scikit-learn, SciPy, pandas or NetworkX.

Built from my solo coursework for **COL2010 Data Science** (Prof. Maya Ramanath, IIT Delhi, 2026), then reorganised by algorithm, tested and extended.

![Five clustering algorithms on six 2-D geometries](figures/clustering_geometry.png)

## Results at a glance

| Area | Result | How it was checked |
|---|---|---|
| K-means | Same labels as `sklearn.cluster.KMeans` from the same start; centroids within 1e-8 | `tests/test_clustering.py` |
| Agglomerative (single / complete / average) | Every merge height equal to `scipy.cluster.hierarchy.linkage` within 1e-10 | same |
| DBSCAN | Labels identical to `sklearn.cluster.DBSCAN` on 3 datasets | same |
| Silhouette, NMI, Rand index, PCA | Equal to scikit-learn within 1e-10 (PCA up to sign) | same |
| Non-convex shapes | DBSCAN NMI **1.00** on moons and circles, where K-means scores 0.19 and 0.00 | `demos/clustering_lab.py` |
| High dimensions | PCA from 50 to 5 dimensions lifts K-means NMI from 0.59 to **0.70** | same |
| BIRCH | 6,000 points summarised in **18** leaf CF entries, NMI 0.999 | same |
| Entity resolution | Blocking cuts 15.8M possible pairs to 30,662 (**99.8%** fewer) and keeps **99.8%** of true duplicates; matching reaches **100%** precision and **97.6%** recall | `demos/data_cleaning.py`, scored against generator ground truth |
| Classifiers | Same test accuracy as scikit-learn in 16 of 18 runs for k-NN, Gaussian NB, logistic regression and trees (the 2 tree gaps come from equal-gain tie-breaking) | `demos/classifiers.py` |
| Ridge | On 40 points with a degree-9 polynomial, error on fresh data falls from 0.376 to **0.118** and the coefficient norm from 59 to 3 | `demos/regression.py` |
| SQL | 34 queries, including recursive CTEs for shortest routes, cycle detection, reachability under failure and bill-of-materials rollups, each cross-checked against pandas / NetworkX | `tests/test_sql.py` |

109 tests, about 25 s on a laptop: `pytest`.

## Layout

```
dsalgo/
  clustering/      kmeans.py (Lloyd, K-means++, mini-batch), hierarchical.py (Lance-Williams),
                   density.py (DBSCAN), birch.py (CF summaries), pca.py, validation.py
  classification/  knn.py, naive_bayes.py, linear.py (logistic GD, softmax, SVM objective, RBF),
                   trees.py (Gini tree, bootstrap/OOB, random forest), metrics.py
  regression/      least_squares.py (OLS, ridge, degree / lambda selection, learning curves)
  cleaning/        profiling.py, similarity.py, entity_resolution.py, missing_data.py,
                   outliers.py, features.py (leak-free model matrix)
  sql/             queries.py (34 raw-SQL functions over SQLite)
  datasets/        generators: dirty customer DB with ground truth, logistics DB, clustering suites
tests/             one file per area; every check compares against an independent reference
demos/             scripts that write results/*.json and figures/*.png
```

Clustering, classification (except the random forest's base tree) and regression use NumPy only. The cleaning module uses scikit-learn's imputers, scalers and LOF, and RapidFuzz for string similarity. Those are library exercises by design; the work is in combining them.

## Run it

```bash
pip install -e ".[test]"
pytest                                    # 109 tests
python demos/clustering_lab.py            # figures/clustering_*.png, results/clustering.json
python demos/data_cleaning.py
python demos/classifiers.py
python demos/regression.py
python demos/sql_tour.py
```

(If you haven't installed the package, prefix each demo with `PYTHONPATH=.:demos`.) Every dataset is generated locally or bundled with scikit-learn, so no download is needed. Penguins uses the optional `palmerpenguins` package.

## What the experiments show

**Clustering geometry** (figure above). K-means, mini-batch K-means and BIRCH all assume compact, roughly spherical groups. They agree on blobs and fail together on moons and circles. DBSCAN follows density, so it recovers both non-convex shapes exactly and labels the scattered points in the noise set as noise. Its weak spot is varying density: one `eps` cannot fit both the tight and the diffuse cluster in the unequal-density set.

**Real data (NMI against the known labels).**

| | K-means | Mini-batch | Agglomerative (avg) | DBSCAN | BIRCH |
|---|---|---|---|---|---|
| iris | 0.59 | 0.65 | 0.73 | 0.70 | 0.72 |
| wine | **0.89** | 0.85 | 0.03 | 0.48 | 0.45 |
| penguins | **0.79** | 0.66 | 0.76 | 0.62 | 0.77 |
| digits 0-4 (64-D) | **0.68** | 0.53 | 0.04 | 0.05 | 0.53 |

Average linkage collapses wine and digits into one large cluster plus a few tiny ones. In 13 or 64 dimensions, a single outlying point merges last and becomes its own "cluster". DBSCAN has the same problem in 64-D, where distances concentrate and one `eps` stops separating anything.

**High dimensions.** In the 50-D set (5 informative coordinates, 45 noise), the mean ratio of each point's nearest to farthest neighbour is 0.60, so distances barely discriminate. Projecting onto 5 principal components before K-means raises NMI from 0.59 to 0.70. Keeping 10 or 20 components lets the noise back in.

**Scalability** (wall-clock, one core).

| N | K-means | Mini-batch K-means | BIRCH | BIRCH leaf CFs |
|---|---|---|---|---|
| 500 | 0.3 ms | 40 ms | 6 ms | 15 |
| 2,000 | 1 ms | 50 ms | 26 ms | 16 |
| 6,000 | 2 ms | 82 ms | 94 ms | 18 |

At these sizes, fully vectorised Lloyd iterations are fastest. Mini-batch K-means updates one point at a time, following Sculley's algorithm, so a Python loop dominates its cost. The useful scaling property here is BIRCH's: the number of leaf summaries stays near 18 while N grows twelve-fold, so the global clustering step never sees more than a few dozen points.

**Data cleaning** (5,615 customer rows with 617 known duplicate pairs).

![Entity resolution score distribution and threshold sweep](figures/cleaning_entity_resolution.png)

The pipeline runs these steps in order:

1. **Standardise:** Unicode normalisation, case and whitespace, the last 10 phone digits, city aliases. Distinct cities fall from 40 spellings to 10.
2. **Block:** same city and birth year, or the same last four phone digits.
3. **Score:** a weighted mean over the fields that are present, so a missing e-mail is no evidence rather than evidence against.
4. **Merge:** matches are joined with union-find into golden records that keep their source rows.

It finds 5,015 entities against 5,000 true ones (adjusted Rand index 0.988). Scores between 0.58 and 0.80 go to a 297-pair review queue instead of being auto-merged.

Imputation is scored only on cells hidden from a clean copy. In this generator, age, income and household size are drawn independently, so there is nothing for KNN or iterative imputation to borrow, and median imputation is as good as anything. That is the expected result, and the reason the evaluation masks known cells instead of trusting a method's reputation.

**Classification.** With hyperparameters chosen on a validation split and frozen before testing, the from-scratch k-NN, Gaussian NB and logistic regression give the same test accuracy as scikit-learn on breast cancer, wine, digits, moons and circles. Linear logistic regression scores 0.485 on circles (chance level), which is the point of including that dataset.

![Decision regions on moons](figures/classification_moons.png)

**Regression.**

![Degree selection, ridge and learning curves](figures/regression.png)

## Notes on correctness

- Ties are part of the spec: K-NN distance ties go to the lower row index, class ties to the smallest label, and equal-gain tree splits to the first feature and threshold. scikit-learn's trees shuffle features at each node, so on wine its own trees disagree with each other by up to 17% across `random_state`. The tree tests therefore compare training fit everywhere, and exact predictions only on 2-D data where ties are rare.
- Logistic regression by plain gradient descent is correct but slow on near-separable data such as breast cancer with 4 features. The convergence test uses well-conditioned data.
- Gaussian NB uses an absolute variance floor of 1e-9, while scikit-learn adds a variance-relative smoothing term. On digits, some pixels are constant within a class, so the two legitimately differ there.

## How this was built

The algorithm implementations and SQL queries come from my COL2010 coursework, refactored by algorithm with clearer names, docstrings and a few robustness fixes: union-find instead of recursive DFS, K-means++ with duplicate points, zero-MAD guards, and returning λ as a float. The data generators, tests and demos make every result reproducible without the course's files.

## Licence

MIT © 2026 Deepanshu Yadav
