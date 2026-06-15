r"""
Use this module to write your answers to the questions in the notebook.

Note: Inside the answer strings you can use Markdown format and also LaTeX
math (delimited with $$).
"""


CUSTOM_DATA_URL = None


def vae_hyperparams():
    hypers = dict(
        batch_size=0, h_dim=0, z_dim=0, x_sigma2=0, learn_rate=0.0, betas=(0.0, 0.0),
    )
    # TODO: Tweak the hyperparameters to generate a former president.
    # ====== YOUR CODE: ======
    hypers.update(batch_size=64, h_dim=512, z_dim=64, x_sigma2=0.1, learn_rate=1e-3, betas=(0.5, 0.999))
    # ========================
    return hypers


part2_q1 = r"""
**Your answer:**
`x_sigma2` is the assumed variance of the image likelihood. It controls the
relative weight of the reconstruction term: a low value makes reconstruction
errors expensive, so the model focuses on sharper, more faithful images; a high
value weakens that term, so the KL term dominates more and reconstructions may
be smoother or less detailed.
"""

part2_q2 = r"""
**Your answer:**
The reconstruction loss encourages the decoder to produce images close to the
input, while the KL divergence pushes the approximate posterior
`q(z|x)` toward the standard normal prior. The KL term makes latent codes occupy
a smooth, regular region instead of arbitrary separated clusters. This lets us
sample from the prior and decode meaningful images, and it also encourages
interpolation between latent points to behave smoothly.

"""

part2_q3 = r"""
**Your answer:**
We maximize the evidence `p(X)` because it is the probability the model assigns
to the observed data. Maximizing it directly trains the generative model to make
the training examples likely. Since the exact marginal over latent variables is
usually intractable, the VAE optimizes the ELBO, a tractable lower bound on the
log evidence.
"""

part2_q4 = r"""
**Your answer:**
The variance must be positive, but an unconstrained neural-network output can be
any real number. Predicting `log(sigma^2)` lets the network use unconstrained
outputs and then recover a positive variance with `exp`. It is also numerically
more stable because variances can span many scales.
"""

# ==============
