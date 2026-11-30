# Step 8 Connect the classifier to the mathematics

[All step guides](./README.md)

## 1 Goal

Explain what the logistic classifier computes, what objective it minimizes, and how its gradients are obtained. The completed optional implementation also checks that a manually coded optimizer solves the same mathematical problem as a library reference.

This step explains logistic regression as the teaching model. It does not imply that logistic regression must become the final selected classifier.

## 2 How the goal was reached

The derivation starts with the 1,600-by-27 transformed fitting matrix. Each row produces three logits and then three softmax probabilities:

```text
Z = XW + b
P[i,k] = exp(Z[i,k]) / sum_j exp(Z[i,j])
```

Here, W has shape 27-by-3 and b contains three intercepts. Class prediction chooses the largest probability. The objective is mean negative log probability of the true class, plus an L2 penalty on W:

```text
J = -(1/n) sum_i log P[i, true_class_i] + (lambda/2) ||W||^2
```

The explanation derives the residual `P - Y`, where Y is the one-hot target matrix, and obtains:

```text
dW = X.T @ (P - Y) / n + lambda * W
db = mean(P - Y, axis=0)
```

Intercepts are not penalized. Inspection of the installed unweighted L-BFGS convention established `lambda = 1/(C*n)` for this objective. With C=1 and n=1,600, lambda is 0.000625; a different mean/sum convention would require different scaling.

A float64 NumPy implementation used stable log-softmax and full-batch gradient descent with training-only Armijo backtracking. Central finite differences checked all fifteen parameters of a small example, with maximum absolute gradient error about 1.95e-11. Further checks covered extreme logits, probability normalization, shift invariance, unpenalized intercepts, and learning a simple synthetic problem.

On the project data, NumPy gradient descent converged in 7,031 iterations. Against a tightly converged L-BFGS reference using the same preprocessing and regularization, the objective gap was about 5e-13 and maximum validation probability difference about 6.2e-7, with identical predicted labels. Validation was a numerical comparison, not an optimizer stopping or tuning input.

## 3 Why this step is needed in the pipeline

Library calls hide important distinctions between model, loss, and optimizer. The derivation makes regularization, probability output, dimensions, and gradient scaling explicit. Numerical verification provides evidence that the implementation matches those equations.

It also prevents a misleading optimizer comparison: two methods must minimize the same objective before their results can be interpreted as agreement or disagreement. This step supplies the course-math explanation independently of which model later wins predictive selection.

## 4 Repository resources

| Resource | What to look for |
| --- | --- |
| [Softmax derivation](../../reports/SOFTMAX_MATH.md) | Equations, shapes, chain rule, regularization, separability, and shift invariance. |
| [NumPy classifier](../../src/softmax.py) | Stable objective/gradient, gradient checking, and gradient descent. |
| [Matched experiment](../../src/softmax_experiment.py) | Local library-scaling check and NumPy/reference comparison. |
| [Numerical summary](../../reports/softmax_math_summary.json) | Measured errors, optimizer history, settings, and hashes. |
| [Math notebook](../../notebooks/02b_softmax_math.ipynb) and [tests](../../tests/test_softmax.py) | Executed verification and focused numerical checks. |
| [Assignment 3](../../Assigments/assignment_3_3.py) and [Assignment 5](../../Assigments/assignment_5.py) | Q10–Q11 for classification gradients/separability; Q2 for gradient checks, respectively. |
