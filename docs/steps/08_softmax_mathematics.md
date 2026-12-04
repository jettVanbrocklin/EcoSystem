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

## 5 Glossary

- **Logistic regression:** A classifier that computes weighted input scores and turns them into probabilities. This guide covers its multiclass softmax form.
- **Matrix and shape:** A rectangular array of numbers and its row/column counts. X has one row per record and one column per transformed feature.
- **Weight and intercept:** W contains learned feature multipliers; b contains class-specific offsets that apply even when transformed feature values are zero.
- **Logit:** A class score before conversion into a probability. A logit is not itself constrained to the interval from zero to one.
- **Exponential and logarithm:** `exp(z)` means e raised to z; `log(p)` is its inverse, the natural logarithm. Logarithms turn products of true-class probabilities into sums for the loss calculation.
- **Softmax:** The function that exponentiates class logits and divides by their sum, producing nonnegative probabilities that sum to one.
- **One-hot target matrix:** A matrix Y with one in each row's true-class column and zeros in its other class columns.
- **Cross-entropy:** Mean negative log probability of the observed true classes. Lower loss means more probability is assigned to the correct answers on average.
- **L2 penalty:** A term proportional to the sum of squared entries of W. The squared norm in the objective is that sum over every feature/class weight.
- **Lambda and C:** Lambda multiplies the penalty in the stated mean-loss objective. C is the library's inverse regularization setting; for the installed unweighted L-BFGS convention, lambda equals `1 / (C * n)`.
- **Gradient:** The collection of derivatives describing how the objective changes as each parameter changes. Moving against the gradient can reduce the objective.
- **Chain rule:** The differentiation rule for a composition of functions, used here to pass changes through logits, softmax probabilities, and loss.
- **Residual P minus Y:** The difference between predicted class probabilities and one-hot true labels. It supplies the data-error term in the gradient.
- **Transpose:** Swapping a matrix's rows and columns; `X.T` is the transpose of X.
- **Full-batch gradient descent:** Computing each update from all fitting rows rather than a smaller randomly selected batch.
- **Learning rate or step size:** The multiplier controlling how far a gradient update moves the parameters.
- **Armijo backtracking:** A step-size procedure that tries smaller updates until the training objective decreases sufficiently relative to the proposed direction.
- **Stable log-softmax:** Computing log probabilities directly with a shifted-logit formula that avoids unnecessary overflow and loss of tiny probabilities.
- **Float64:** A 64-bit floating-point representation used to improve numerical precision in these checks; it is still approximate arithmetic.
- **Central finite differences:** Estimating a derivative from objective values at a small positive and negative parameter perturbation, then comparing it with the analytic gradient.
- **L-BFGS:** Limited-memory Broyden–Fletcher–Goldfarb–Shanno, a method that uses recent updates and gradients to approximate curvature without storing the full curvature matrix.
- **Convergence tolerance:** A numerical stopping threshold. A smaller tolerance demands a tighter numerical solution but does not establish better generalization.
- **Objective and probability gaps:** Differences between the two implementations' objective values or predicted probabilities; small gaps support numerical agreement on the same problem.
- **Separability:** A situation in which model boundaries can perfectly separate fitting classes. Without regularization, logistic weights may grow without a finite optimum in such cases.
- **Shift invariance:** Adding the same offset to all logits in a row leaves softmax probabilities unchanged; it does not imply every regularization penalty is unchanged.
