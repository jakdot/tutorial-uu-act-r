# code for ex 5 below
# answers:
# 2. the actual value used to generate the data was 0.5.
# The probabilistic model doesn't allow us to infer this value with high certainty. This points to some fundamental issues with the model.
# 3. Some issues with the model:
# (a) ACT-R model is only used for the mu parameter within a normal likelihood.
# It would be better to translate the model into a likelihood function (see Fisher et al "Fundamental tools for developing likelihood functions within ACT-R" 2022).
# (b) The prior on on latency factor is quite arbitrary. To come up with a better prior distribution it's a good idea to run prior predictive checks.
# (c) The ACT-R model used for the mu parameter contains a probabilistic component itself. This makes the estimation more difficult.




@as_op(
    itypes=[pt.dscalar],
    otypes=[pt.dvector]
)
def latency(lf):

    # 2 x grammatical, 2 x ungrammatical
    conditions = [("sg", "sg"), ("pl", "sg"), ("sg", "pl"), ("pl", "pl")]
    def trial_(attractor_nb, verb_nb):
        return trial(attractor_nb, verb_nb, {**models["both"], "latency_factor":lf})
    results = [trial_(a, v) for a, v in conditions]
    results = [r["rt"] * 1000 for r in results if r["rt"] is not None]
    return np.array(results)



dt = pd.read_csv("data/data.csv")["mean RT (ms)"].to_numpy()


with pm.Model() as model:
    lf = pm.Gamma(name="lf", alpha=5, beta=14)
    actr_mu = latency(lf)

    grammatical = pm.Data("grammatical", dt[:2])
    ungrammatical = pm.Data("ungrammatical", dt[-2:])

    mu_gram = pm.Normal("gram_est", mu=actr_mu[:2], sigma=20, observed=grammatical)
    mu_ungram = pm.Normal("ungram_est", mu=actr_mu[-2:], sigma=20, observed=ungrammatical)

with model:
    step = pm.Metropolis()
    idata = pm.sample(
        tune=1000,
        draws=1000,
        step=step,
        chains=4,)
    idata.to_netcdf("data/samples.nc")
