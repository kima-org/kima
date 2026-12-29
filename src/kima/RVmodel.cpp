#include "RVmodel.h"

#define TIMING false
#define DEBUG false

const double halflog2pi = 0.5*log(2.*M_PI);


void RVmodel::initialize_from_data(RVdata& data)
{
    #if DEBUG
    std::cout << std::endl << "initialize_from_data started" << std::endl;
    std::cout << "data.number_instruments:" << data.number_instruments << std::endl;
    std::cout << "data.number_indicators:" << data.number_indicators << std::endl;
    #endif

    offsets.resize(data.number_instruments - 1);
    jitters.resize(data.number_instruments);
    betas.resize(data.number_indicators);
    individual_offset_prior.resize(data.number_instruments - 1);

    // resize RV model vector
    mu.resize(data.N());
    mu_bkg.resize(data.N());

    // set default conditional priors that depend on data
    auto conditional = planets.get_conditional_prior();
    conditional->set_default_priors(data);
    
    #if DEBUG
    std::cout << std::endl << "initialize_from_data done" << std::endl;
    #endif
}


void RVmodel::set_known_object(size_t n)
{
    known_object = true;
    n_known_object = n;
    // planet_perturb_prob = 0.5;
    // jitKO_perturb_prob = 0.3;

    KO_Pprior.resize(n);
    KO_Kprior.resize(n);
    KO_eprior.resize(n);
    KO_phiprior.resize(n);
    KO_wprior.resize(n);

    KO_P.resize(n);
    KO_K.resize(n);
    KO_e.resize(n);
    KO_phi.resize(n);
    KO_w.resize(n);
}

void RVmodel::set_transiting_planet(size_t n)
{
    transiting_planet = true;
    n_transiting_planet = n;
    // planet_perturb_prob = 0.5;
    // jitKO_perturb_prob = 0.3;

    TR_Pprior.resize(n);
    TR_Kprior.resize(n);
    TR_eprior.resize(n);
    TR_Tcprior.resize(n);
    TR_wprior.resize(n);

    TR_P.resize(n);
    TR_K.resize(n);
    TR_e.resize(n);
    TR_Tc.resize(n);
    TR_w.resize(n);
}

void RVmodel::set_apodized_keplerians(size_t n)
{
    apodized_keplerians = true;
    n_apodized_keplerians = n;

    AK_Pprior.resize(n);
    AK_Kprior.resize(n);
    AK_eprior.resize(n);
    AK_phiprior.resize(n);
    AK_wprior.resize(n);
    AK_tauprior.resize(n);
    AK_t0prior.resize(n);

    AK_P.resize(n);
    AK_K.resize(n);
    AK_e.resize(n);
    AK_phi.resize(n);
    AK_w.resize(n);
    AK_tau.resize(n);
    AK_t0.resize(n);
}


/* set default priors if the user didn't change them */
void RVmodel::setPriors()  // BUG: should be done by only one thread!
{
    auto defaults = DefaultPriors(data);

    if (!beta_prior)
        beta_prior = defaults.get("beta_prior");

    if (!Cprior) 
        Cprior = defaults.get("Cprior");

    if (marginalise_C) {
        // as per https://gitlab.cern.ch/gaudi/Gaudi/-/merge_requests/970
        auto bare_ptr = Cprior.get();
        if (typeid(*bare_ptr) != typeid(Gaussian)) {
            std::string msg = "Cprior must be Gaussian when marginalising C";
            // msg = msg + typeid(*Cprior).name();
            throw std::runtime_error(msg);
        }
    }

    if (!Jprior)
        Jprior = defaults.get("Jprior");

    if (data._multi && !stellar_jitter_prior)
        stellar_jitter_prior = defaults.get("stellar_jitter_prior");

    if (jitter_propto_indicator && !jitter_slope_prior)
        jitter_slope_prior = make_prior<Uniform>(0, 50);

    if (trend)
    {
        if (degree == 0)
            throw std::logic_error("trend=true but degree=0");
        if (degree > 3)
            throw std::range_error("can't go higher than 3rd degree trends");
        if (degree >= 1 && !slope_prior)
            slope_prior = defaults.get("slope_prior");
        if (degree >= 2 && !quadr_prior)
            quadr_prior = defaults.get("quadr_prior");
        if (degree == 3 && !cubic_prior)
            cubic_prior = defaults.get("cubic_prior");
    }

    if (data._multi && !offsets_prior)
        offsets_prior = defaults.get("offsets_prior");

    for (size_t j = 0; j < data.number_instruments - 1; j++)
    {
        // if individual_offset_prior is not (re)defined, assign it offsets_prior
        if (!individual_offset_prior[j])
            individual_offset_prior[j] = offsets_prior;
    }

    // KO mode!
    if (known_object) { 
        for (size_t i = 0; i < n_known_object; i++)
        {
            if (!KO_Pprior[i] || !KO_Kprior[i] || !KO_eprior[i] || !KO_phiprior[i] || !KO_wprior[i])
            {
                std::string p = "KO_Pprior, KO_Kprior, KO_eprior, KO_phiprior, KO_wprior";
                std::string msg = "When known_object=true, must set priors for each of " + p;
                throw std::logic_error(msg);
            }
        }
    }

    if (transiting_planet)
    {
        for (size_t i = 0; i < n_transiting_planet; i++)
        {
            if (!TR_Pprior[i] || !TR_Kprior[i] || !TR_eprior[i] || !TR_Tcprior[i] || !TR_wprior[i])
            {
                std::string p = "TR_Pprior, TR_Kprior, TR_eprior, TR_Tcprior, TR_wprior";
                std::string msg = "When transiting_planet=true, must set priors for each of " + p;
                throw std::logic_error(msg);
            }
        }
    }

    if (apodized_keplerians)
    {
        for (size_t i = 0; i < n_apodized_keplerians; i++)
        {
            if (!AK_Pprior[i] || !AK_Kprior[i] || !AK_eprior[i] || !AK_phiprior[i] || !AK_wprior[i] || !AK_tauprior[i] || !AK_t0prior[i])
            {
                std::string msg = "When apodized_keplerians=true, must set priors for each of AK_Pprior, AK_Kprior, AK_eprior, AK_phiprior, AK_wprior, AK_tauprior, AK_t0prior";
                throw std::logic_error(msg);
            }
        }
    }

    if (studentt && !nu_prior)
        nu_prior = defaults.get("nu_prior");
    
    if (studentt && marginalise_C) {
        std::cerr << "Warning: marginalise_C for student-t likelihood is an approximation!" << std::endl;
    }

    #if DEBUG
    std::cout << std::endl << "setPriors done" << std::endl;
    #endif

}


void RVmodel::from_prior(RNG& rng)
{
    // preliminaries
    setPriors();
    save_setup();

    planets.from_prior(rng);
    planets.consolidate_diff();

    if (marginalise_C)
        background = 0.0;
    else
        background = Cprior->generate(rng);

    if(data._multi)
    {
        for (int i = 0; i < offsets.size(); i++)
            offsets[i] = individual_offset_prior[i]->generate(rng);
        for (int i = 0; i < jitters.size(); i++)
            jitters[i] = Jprior->generate(rng);
        stellar_jitter = stellar_jitter_prior->generate(rng);
    }
    else
    {
        jitter = Jprior->generate(rng);
    }

    if (jitter_propto_indicator)
        jitter_propto_indicator_slope = jitter_slope_prior->generate(rng);

    if(trend)
    {
        if (degree >= 1) slope = slope_prior->generate(rng);
        if (degree >= 2) quadr = quadr_prior->generate(rng);
        if (degree == 3) cubic = cubic_prior->generate(rng);
    }

    if (indicator_correlations)
    {
        for (int i = 0; i < data.number_indicators; i++)
            betas[i] = beta_prior->generate(rng);
    }

    if (known_object) { // KO mode!
        for (int i = 0; i < n_known_object; i++)
        {
            KO_P[i] = KO_Pprior[i]->generate(rng);
            KO_K[i] = KO_Kprior[i]->generate(rng);
            KO_e[i] = KO_eprior[i]->generate(rng);
            KO_phi[i] = KO_phiprior[i]->generate(rng);
            KO_w[i] = KO_wprior[i]->generate(rng);
        }
    }

    if (transiting_planet) {
        for (int i = 0; i < n_transiting_planet; i++)
        {
            TR_P[i] = TR_Pprior[i]->generate(rng);
            TR_K[i] = TR_Kprior[i]->generate(rng);
            TR_e[i] = TR_eprior[i]->generate(rng);
            TR_Tc[i] = TR_Tcprior[i]->generate(rng);
            TR_w[i] = TR_wprior[i]->generate(rng);
        }
    }

    if (apodized_keplerians) {
        for (int i = 0; i < n_apodized_keplerians; i++)
        {
            AK_P[i] = AK_Pprior[i]->generate(rng);
            AK_K[i] = AK_Kprior[i]->generate(rng);
            AK_e[i] = AK_eprior[i]->generate(rng);
            AK_phi[i] = AK_phiprior[i]->generate(rng);
            AK_w[i] = AK_wprior[i]->generate(rng);
            AK_tau[i] = AK_tauprior[i]->generate(rng);
            AK_t0[i] = AK_t0prior[i]->generate(rng);
        }
    }

    if (studentt)
        nu = nu_prior->generate(rng);

    calculate_mu();
    calculate_mu_bkg();

    #if DEBUG
    std::cout << std::endl << "from_prior done" << std::endl;
    #endif
}

/**
 * @brief Calculate the full RV model
 * 
*/
void RVmodel::calculate_mu()
{
    size_t N = data.N();

    // Update or from scratch?
    bool update = (planets.get_added().size() < planets.get_components().size()) &&
            (staleness <= 10);

    // Get the components
    const vector< vector<double> >& components = (update)?(planets.get_added()):
                (planets.get_components());
    // at this point, components has:
    //  if updating: only the added planets' parameters
    //  if from scratch: all the planets' parameters

    // Zero the signal
    if(!update) // not updating, means recalculate everything
    {
        staleness = 0;
        mu.assign(mu.size(), 0.0);
        // if(trend)
        // {
        //     double tmid = data.trend_epoch;
        //     for(size_t i=0; i<N; i++)
        //     {
        //         mu[i] += slope * (data.t[i] - tmid) +
        //                  quadr * pow(data.t[i] - tmid, 2) +
        //                  cubic * pow(data.t[i] - tmid, 3);
        //     }
        // }

        // if(data._multi)
        // {
        //     for(size_t j=0; j<offsets.size(); j++)
        //     {
        //         for(size_t i=0; i<N; i++)
        //         {
        //             if (data.obsi[i] == j+1) { mu[i] += offsets[j]; }
        //         }
        //     }
        // }

        // if(indicator_correlations)
        // {
        //     for (size_t j = 0; j < data.number_indicators; j++)
        //     {
        //         double mean = data.get_actind_mean(j);
        //         for (size_t i = 0; i < N; i++)
        //             mu[i] += betas[j] * (data.actind[j][i] - mean);
        //     }
        // }

        if (known_object) { // KO mode!
            add_known_object();
        }

        if (transiting_planet) {
            add_transiting_planet();
        }

        if (apodized_keplerians) {
            add_apodized_keplerians();
        }
    }

    else // just updating (adding) planets
        staleness++;


    #if TIMING
    auto begin = std::chrono::high_resolution_clock::now();  // start timing
    #endif


    double P, K, phi, ecc, omega;
    for(size_t j=0; j<components.size(); j++)
    {
        if(false) //hyperpriors
            P = exp(components[j][0]);
        else
            P = components[j][0];
        //cout << "P: " << P << endl;

        K = components[j][1];
        phi = components[j][2];
        ecc = components[j][3];
        omega = components[j][4];

        vector<double> v(N);

        if (optimize_equal_times) {
            auto v_u = brandt::keplerian(data.get_unique_t(), P, K, ecc, omega, phi, data.M0_epoch);
            v = reconstruct_unique_times(v_u);
        }
        else {
            v = brandt::keplerian(data.t, P, K, ecc, omega, phi, data.M0_epoch);
        }

        for (size_t i = 0; i < N; i++)
            mu[i] += v[i];
    }

    #if DEBUG
    std::cout << std::endl << "calculate_mu done" << std::endl;
    #endif

    #if TIMING
    auto end = std::chrono::high_resolution_clock::now();
    cout << "Model eval took " << std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count()*1E-6 << " ms" << std::endl;
    #endif

}

vector<double> RVmodel::reconstruct_unique_times(vector<double>& v)
{
    vector<double> vfull(data.t.size());
    auto ind = data._inverse_time_indices();
    for (size_t i = 0; i < data.t.size(); i++) {
        vfull[i] = v[ind[i]];
    }
    return vfull;
}


void RVmodel::remove_known_object()
{
    for (int j = 0; j < n_known_object; j++) {
        auto v = brandt::keplerian(data.t, KO_P[j], KO_K[j], KO_e[j], KO_w[j], KO_phi[j], data.M0_epoch);
        for (size_t i = 0; i < data.N(); i++) {
            mu[i] -= v[i];
        }
    }
}

void RVmodel::add_known_object()
{
    for (int j = 0; j < n_known_object; j++) {
        auto v = brandt::keplerian(data.t, KO_P[j], KO_K[j], KO_e[j], KO_w[j], KO_phi[j], data.M0_epoch);
        for (size_t i = 0; i < data.N(); i++) {
            mu[i] += v[i];
        }
    }
}

void RVmodel::remove_transiting_planet()
{
    for (int j = 0; j < n_transiting_planet; j++) {
        double ecc = TR_e[j];
        double f = M_PI/2 - TR_w[j];  // true anomaly at conjunction
        double E = 2.0 * atan(tan(f/2) * sqrt((1-ecc)/(1+ecc)));  // eccentric anomaly at conjunction
        double M = E - ecc * sin(E);  // mean anomaly at conjunction
        auto v = brandt::keplerian(data.t, TR_P[j], TR_K[j], TR_e[j], TR_w[j], M, TR_Tc[j]);
        for (size_t i = 0; i < data.N(); i++)
        {
            mu[i] -= v[i];
        }
    }
}

void RVmodel::add_transiting_planet()
{
    for (int j = 0; j < n_transiting_planet; j++) {
        double ecc = TR_e[j];
        double f = M_PI/2 - TR_w[j];  // true anomaly at conjunction
        double E = 2.0 * atan(tan(f/2) * sqrt((1-ecc)/(1+ecc)));  // eccentric anomaly at conjunction
        double M = E - ecc * sin(E);  // mean anomaly at conjunction
        auto v = brandt::keplerian(data.t, TR_P[j], TR_K[j], TR_e[j], TR_w[j], M, TR_Tc[j]);
        for (size_t i = 0; i < data.N(); i++)
        {
            mu[i] += v[i];
        }
    }
}

void RVmodel::remove_apodized_keplerians()
{
    for (int j = 0; j < n_apodized_keplerians; j++) {
        auto v = brandt::keplerian(data.t, AK_P[j], AK_K[j], AK_e[j], AK_w[j], AK_phi[j], data.M0_epoch);
        auto apod = gaussian(data.t, AK_t0[j], AK_tau[j]);
        for (size_t i = 0; i < data.N(); i++) {
            mu[i] -= apod[i] * v[i];
        }
    }
}

void RVmodel::add_apodized_keplerians()
{
    for (int j = 0; j < n_apodized_keplerians; j++) {
        auto v = brandt::keplerian(data.t, AK_P[j], AK_K[j], AK_e[j], AK_w[j], AK_phi[j], data.M0_epoch);
        auto apod = gaussian(data.t, AK_t0[j], AK_tau[j]);
        for (size_t i = 0; i < data.N(); i++) {
            mu[i] += apod[i] * v[i];
        }
    }
}



int RVmodel::is_stable() const
{
    // Get the components
    const vector< vector<double> >& components = planets.get_components();
    if (components.size() == 0 && !known_object)
        return 0;
    
    int stable_planets = 0;
    int stable_known_object = 0;
    // int stable_transiting_planet = 0;

    if (components.size() != 0) {
        if (known_object) {
            vector<vector<double>> all_components;
            all_components.insert(all_components.end(), components.begin(), components.end());
            all_components.resize(components.size() + n_known_object);
            size_t i = 0;
            for (size_t j = components.size(); j < components.size() + n_known_object; j++) {
                all_components[j] = {KO_P[i], KO_K[i], KO_phi[i], KO_e[i], KO_w[i]};
                i++;
            }
            stable_planets = AMD::AMD_stable(all_components, star_mass);
        }
        else {
            stable_planets = AMD::AMD_stable(components, star_mass);
        }
        return stable_planets;
    }

    if (known_object) {
        vector<vector<double>> ko_components;
        ko_components.resize(n_known_object);
        for (int j = 0; j < n_known_object; j++) {
            ko_components[j] = {KO_P[j], KO_K[j], KO_phi[j], KO_e[j], KO_w[j]};
        }
        stable_known_object = AMD::AMD_stable(ko_components, star_mass);
        return stable_known_object;
    }

    // if (transiting_planet) {
    //     vector<vector<double>> tr_components;
    //     tr_components.resize(n_transiting_planet);
    //     for (int j = 0; j < n_transiting_planet; j++) {
    //         tr_components[j] = {TR_P[j], TR_K[j], Tc, TR_e[j], TR_w[j]};
    //     }
    //     stable_transiting_planet = AMD::AMD_stable(tr_components, star_mass);
    // }

    // should never get here
    return 0;
}


double RVmodel::perturb(RNG& rng)
{
    #if TIMING
    auto begin = std::chrono::high_resolution_clock::now();  // start timing
    #endif

    auto actind = data.get_actind();
    double logH = 0.;
    double tmid = data.trend_epoch;

    if(npmax > 0 && rng.rand() <= planet_perturb_prob) // perturb planet parameters
    {
        logH += planets.perturb(rng, false);
        planets.consolidate_diff();

        calculate_mu();
    }
    else if(rng.rand() <= jitKO_perturb_prob) // perturb jitter(s) + known_object
    {
        if(data._multi)
        {
            logH += stellar_jitter_prior->perturb(stellar_jitter, rng);
            for (int i = 0; i < jitters.size(); i++)
                logH += Jprior->perturb(jitters[i], rng);
        }
        else
        {
            logH += Jprior->perturb(jitter, rng);
        }

        if (jitter_propto_indicator)
            logH += jitter_slope_prior->perturb(jitter_propto_indicator_slope, rng);

        if (studentt)
            logH += nu_prior->perturb(nu, rng);


        if (known_object)
        {
            remove_known_object();

            for (int i = 0; i < n_known_object; i++)
            {
                logH += KO_Pprior[i]->perturb(KO_P[i], rng);
                logH += KO_Kprior[i]->perturb(KO_K[i], rng);
                logH += KO_eprior[i]->perturb(KO_e[i], rng);
                logH += KO_phiprior[i]->perturb(KO_phi[i], rng);
                logH += KO_wprior[i]->perturb(KO_w[i], rng);
            }

            add_known_object();
        }
    
        if (transiting_planet)
        {
            remove_transiting_planet();

            for (int i = 0; i < n_transiting_planet; i++)
            {
                logH += TR_Pprior[i]->perturb(TR_P[i], rng);
                logH += TR_Kprior[i]->perturb(TR_K[i], rng);
                logH += TR_eprior[i]->perturb(TR_e[i], rng);
                logH += TR_Tcprior[i]->perturb(TR_Tc[i], rng);
                logH += TR_wprior[i]->perturb(TR_w[i], rng);
            }

            add_transiting_planet();
        }

        if (apodized_keplerians)
        {
            remove_apodized_keplerians();

            for (int i = 0; i < n_apodized_keplerians; i++)
            {
                logH += AK_Pprior[i]->perturb(AK_P[i], rng);
                logH += AK_Kprior[i]->perturb(AK_K[i], rng);
                logH += AK_eprior[i]->perturb(AK_e[i], rng);
                logH += AK_phiprior[i]->perturb(AK_phi[i], rng);
                logH += AK_wprior[i]->perturb(AK_w[i], rng);
                logH += AK_tauprior[i]->perturb(AK_tau[i], rng);
                logH += AK_t0prior[i]->perturb(AK_t0[i], rng);
            }

            add_apodized_keplerians();
        }
    }
    else
    {
        if (!marginalise_C) {
            // propose new vsys
            logH += Cprior->perturb(background, rng);
        }

        // propose new instrument offsets
        if (data._multi)
        {
            for (size_t j = 0; j < offsets.size(); j++)
            {
                logH += individual_offset_prior[j]->perturb(offsets[j], rng);
            }
        }

        // propose new slope
        if(trend) {
            if (degree >= 1) logH += slope_prior->perturb(slope, rng);
            if (degree >= 2) logH += quadr_prior->perturb(quadr, rng);
            if (degree == 3) logH += cubic_prior->perturb(cubic, rng);
        }

        // propose new indicator correlations
        if(indicator_correlations){
            for (size_t j = 0; j < data.number_indicators; j++)
            {
                logH += beta_prior->perturb(betas[j], rng);
            }
        }

        calculate_mu_bkg();
    }


    #if TIMING
    auto end = std::chrono::high_resolution_clock::now();
    cout << "Perturb took ";
    cout << std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count() * 1e-6;
    cout << " ms" << std::endl;
    #endif

    #if DEBUG
    std::cout << std::endl << "perturb finished" << std::endl;
    #endif

    return logH;
}

void RVmodel::calculate_mu_bkg()
{
    size_t N = data.N();
    auto actind = data.get_actind();
    double tmid = data.trend_epoch;

    if (marginalise_C) {
        mu_bkg.assign(mu_bkg.size(), 0.0);
    }
    else {
        mu_bkg.assign(mu_bkg.size(), background);
    }

    for (size_t i = 0; i < N; i++)
    {
        if(trend) {
            mu_bkg[i] += slope * (data.t[i] - tmid) + 
                         quadr * pow(data.t[i] - tmid, 2) +
                         cubic * pow(data.t[i] - tmid, 3);
        }
        if(data._multi) {
            for(size_t j=0; j<offsets.size(); j++){
                if (data.obsi[i] == j+1) { mu_bkg[i] += offsets[j]; }
            }
        }

        if (indicator_correlations)
        {
            for (size_t j = 0; j < data.number_indicators; j++)
            {
                double mean = data.get_actind_mean(j);
                mu_bkg[i] += betas[j] * (actind[j][i] - mean);
            }
        }
    }

}

/**
 * Calculate the log-likelihood for the current values of the parameters.
 * 
 * @return double the log-likelihood
*/
double RVmodel::log_likelihood() const
{
    const size_t N = data.N();
    const auto& y = data.get_y();
    const auto& sig = data.get_sig();
    const auto& obsi = data.get_obsi();
    const auto& normalized_actind = data.get_normalized_actind();

    double logL = 0.;

    if (enforce_stability){
        int stable = is_stable();
        if (stable != 0)
            return -std::numeric_limits<double>::infinity();
    }


    #if TIMING
    auto begin = std::chrono::high_resolution_clock::now();  // start timing
    #endif

    if (studentt){
        // The following code calculates the log likelihood 
        // in the case of a t-Student model
        if (marginalise_C) {
            logL = marginalised_log_likelihood_StudentT();
        }
        else {
            double var, jit;
            // constant which only depends on nu
            double c_nu = std::lgamma(0.5*(nu + 1.)) - std::lgamma(0.5*nu) - 0.5*log(M_PI*nu);
            for(size_t i=0; i<N; i++)
            {
                if(data._multi) 
                {
                    jit = jitters[obsi[i]-1];
                    var = sig[i]*sig[i] + jit*jit + stellar_jitter*stellar_jitter;
                }
                else
                {
                    var = sig[i]*sig[i] + jitter*jitter;
                }
                
                if (jitter_propto_indicator)
                var += pow(jitter_propto_indicator_slope * normalized_actind[jitter_propto_indicator_index][i], 2);
                
                double resid_squared = pow(y[i] - mu[i] - mu_bkg[i], 2);
                logL += c_nu - 0.5*log(var) - 0.5*(nu + 1) * log(1 + resid_squared / var / nu);
            }
        }
    }

    else {
        // The following code calculates the log likelihood
        // in the case of a Gaussian likelihood
        if (marginalise_C) {
            logL = marginalised_log_likelihood_Gaussian();
        }
        else {
            double var, jit;
            for (size_t i = 0; i < N; i++)
            {
                if(data._multi)
                {
                    jit = jitters[obsi[i]-1];
                    var = sig[i]*sig[i] + jit*jit + stellar_jitter*stellar_jitter;
                }
                else {
                    var = sig[i]*sig[i] + jitter*jitter;
                }
                
                if (jitter_propto_indicator)
                var += pow(jitter_propto_indicator_slope * normalized_actind[jitter_propto_indicator_index][i], 2);
                
                double resid_squared = pow(y[i] - mu[i] - mu_bkg[i], 2);
                logL += - halflog2pi - 0.5*log(var) - 0.5*(resid_squared / var);
            }
        }
    }

    #if TIMING
    auto end = std::chrono::high_resolution_clock::now();
    cout << "Likelihood took " << std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count()*1E-6 << " ms" << std::endl;
    #endif

    if(std::isnan(logL) || std::isinf(logL))
    {
        logL = - std::numeric_limits<double>::infinity();
    }

    #if DEBUG
    std::cout << std::endl << "log_likelihood finished";
    std::cout << "--> logL: " << logL << std::endl;
    #endif

    return logL;
}

double RVmodel::marginalised_log_likelihood_StudentT() const
{
    const size_t N = data.N();
    const auto& y = data.get_y();
    const auto& sig = data.get_sig();
    const auto& obsi = data.get_obsi();
    const auto& normalized_actind = data.get_normalized_actind();

    // extra variance proportional to an activity indicator
    auto indicator_var = [&](size_t i) {
        if (!jitter_propto_indicator) return 0.0;
        return pow(jitter_propto_indicator_slope * normalized_actind[jitter_propto_indicator_index][i], 2);
    };

    const auto [Cprior_mean, Cprior_sigma, _1, _2] = Cprior->getpars();

    const double inv_Cprior_var = 1.0 / (Cprior_sigma * Cprior_sigma);
    const double nu_plus_1 = nu + 1.0;
    const double c_nu = std::lgamma(0.5 * nu_plus_1) 
                      - std::lgamma(0.5 * nu) 
                      - 0.5 * std::log(M_PI * nu);

    std::vector<double> d(N);       // Unshifted residuals (y - mu - mu_bkg)
    std::vector<double> var(N);     // Variance per data point
    std::vector<double> nu_var(N);  // nu * var per data point

    double weighted_sum_d = 0.0;
    double sum_weights = 0.0;

    if (data._multi) {
        double stellar_jitter_sq = stellar_jitter * stellar_jitter;
        for (size_t i = 0; i < N; ++i) {
            double jit = jitters[obsi[i] - 1];
            var[i] = sig[i] * sig[i] + jit * jit + stellar_jitter_sq + indicator_var(i);
            nu_var[i] = nu * var[i];
            d[i] = y[i] - mu[i] - mu_bkg[i];

            double w = 1.0 / var[i];
            weighted_sum_d += d[i] * w;
            sum_weights += w;
        }
    } else {
        double const_jitter_sq = jitter * jitter;
        for (size_t i = 0; i < N; ++i) {
            var[i] = sig[i] * sig[i] + const_jitter_sq + indicator_var(i);
            nu_var[i] = nu * var[i];
            d[i] = y[i] - mu[i] - mu_bkg[i];

            double w = 1.0 / var[i];
            weighted_sum_d += d[i] * w;
            sum_weights += w;
        }
    }

    // initial Guess for C
    double gamma = (weighted_sum_d + Cprior_mean * inv_Cprior_var) / (sum_weights + inv_Cprior_var);

    // Newton-Raphson solver to find C_hat
    const size_t MAX_ITER = 10;
    const double TOL = 1e-7;

    double g_prime = 0.0;
    double g_double_prime = 0.0;

    for (size_t iter = 0; iter < MAX_ITER; ++iter) {
        // prior derivatives
        g_prime = -(gamma - Cprior_mean) * inv_Cprior_var;
        g_double_prime = -inv_Cprior_var;

        // likelihood derivatives
        for (size_t i = 0; i < N; ++i) {
            double r = d[i] - gamma;
            double r2 = r * r;
            double D = nu_var[i] + r2;
            g_prime += nu_plus_1 * r / D;
            g_double_prime += nu_plus_1 * (r2 - nu_var[i]) / (D * D);
        }

        // Newton step: C_new = C - g' / g''
        double step = g_prime / g_double_prime;
        gamma -= step;

        if (std::abs(step) < TOL) {
            break;
        }
    }

    // log prior at C_hat
    double g_hat = -0.5 * std::log(2.0 * M_PI) 
                   - std::log(Cprior_sigma) 
                   - 0.5 * (gamma - Cprior_mean) * (gamma - Cprior_mean) * inv_Cprior_var;

    // log Likelihood at C_hat
    for (size_t i = 0; i < N; ++i) {
        double r = d[i] - gamma;
        double r2 = r * r;
        g_hat += c_nu - 0.5 * std::log(var[i]) - 0.5 * nu_plus_1 * std::log(1.0 + r2 / nu_var[i]);
    }

    // Laplace approximation
    double H = -g_double_prime; // curvature at peak
    double logL_marg = g_hat + 0.5 * std::log(2.0 * M_PI) - 0.5 * std::log(H);

    return logL_marg;
}

double RVmodel::marginalised_log_likelihood_Gaussian() const
{
    const size_t N = data.N();
    const auto& y = data.get_y();
    const auto& sig = data.get_sig();
    const auto& obsi = data.get_obsi();
    const auto& normalized_actind = data.get_normalized_actind();

    // extra variance proportional to an activity indicator
    auto indicator_var = [&](size_t i) {
        if (!jitter_propto_indicator) return 0.0;
        return pow(jitter_propto_indicator_slope * normalized_actind[jitter_propto_indicator_index][i], 2);
    };

    auto [Cprior_mean, Cprior_sigma, _1, _2] = Cprior->getpars();

    double chi0 = 0.0;
    double logdetC = 0.0;
    double S0 = 0.0;
    double S1 = 0.0;
    double var, jit;

    for (size_t i = 0; i < N; ++i)
    {
        if(data._multi)
        {
            jit = jitters[obsi[i] - 1];
            var = sig[i]*sig[i] + jit*jit + stellar_jitter*stellar_jitter;
        }
        else {
            var = sig[i]*sig[i] + jitter*jitter;
        }

        var += indicator_var(i);

        double invvar = 1.0 / var;

        double resid = y[i] - mu[i] - mu_bkg[i] - Cprior_mean;

        chi0 += resid * resid * invvar;
        logdetC += std::log(var);

        S0 += invvar;
        S1 += resid * invvar;
    }

    double A = 1.0 / (Cprior_sigma * Cprior_sigma) + S0;

    // q^T A^{-1} q
    double qAinvq = S1 * S1 / A;

    // log |Lambda| for the 1D prior
    double logdetLambda = 2.0 * std::log(Cprior_sigma);

    double logL =
        -0.5 * (
            static_cast<double>(N) * std::log(2.0 * M_PI)
            + logdetC
            + logdetLambda
            + std::log(A)
            + chi0
            - qAinvq
        );

    return logL;
}

double RVmodel::get_log_likelihood(std::vector<double> parameters)
{
    size_t k = 0;

    if (data._multi)
    {
        stellar_jitter = parameters[k++];
        for (int j = 0; j < jitters.size(); j++)
            jitters[j] = parameters[k++];
    }
    else
        jitter = parameters[k++];

    if (jitter_propto_indicator)
        jitter_propto_indicator_slope = parameters[k++];

    if(trend)
    {
        if (degree >= 1) slope = parameters[k++];
        if (degree >= 2) quadr = parameters[k++];
        if (degree == 3) cubic = parameters[k++];
    }
    
    if (data._multi){
        for (size_t j = 0; j < offsets.size(); j++)
        {
            offsets[j] = parameters[k++];
        }
    }

    if(indicator_correlations){
        for (int j = 0; j < data.number_indicators; j++)
        {
            betas[j] = parameters[k++];
        }
    }
    
    if(known_object){ // KO mode!
        remove_known_object();
        for (auto &P: KO_P)     P = parameters[k++];
        for (auto &K: KO_K)     K = parameters[k++];
        for (auto &phi: KO_phi) phi = parameters[k++];
        for (auto &e: KO_e)     e = parameters[k++];
        for (auto &w: KO_w)     w = parameters[k++];
        add_known_object();
    }

    if(transiting_planet){
        remove_transiting_planet();
        for (auto &P: TR_P)   P = parameters[k++];
        for (auto &K: TR_K)   K = parameters[k++];
        for (auto &Tc: TR_Tc) Tc = parameters[k++];
        for (auto &e: TR_e)   e = parameters[k++];
        for (auto &w: TR_w)   w = parameters[k++];
        add_transiting_planet();
    }

    if (apodized_keplerians)
    {
        remove_apodized_keplerians();
        for (auto &P: AK_P)     P = parameters[k++];
        for (auto &K: AK_K)     K = parameters[k++];
        for (auto &phi: AK_phi) phi = parameters[k++];
        for (auto &e: AK_e)     e = parameters[k++];
        for (auto &w: AK_w)     w = parameters[k++];
        for (auto &tau: AK_tau) tau = parameters[k++];
        for (auto &t0: AK_t0)   t0 = parameters[k++];
        add_apodized_keplerians();
    }

    k++; // n_dimensions
    size_t n_dimensions = 5;

    k++; // npmax
    size_t np = (size_t) parameters[k++];

    std::vector<std::vector<double>> components(np);
    for (size_t i = 0; i < components.size(); i++)
        components[i].reserve(n_dimensions);

    for (size_t j = 0; j < n_dimensions; j++)
    {
        for (size_t i = 0; i < components.size(); i++)
            components[i].push_back(parameters[k++]);

        for (size_t i = components.size(); i < npmax; i++)
            k++; // the "turned-off" Keplerian components
	}
    planets.set_components(components);

    k++; // staleness

    if (studentt)
        nu = parameters[k++];

    background = parameters[k++];

    calculate_mu();
    calculate_mu_bkg();

    // std::cout << "k: " << k << std::endl;
    return log_likelihood();

}

void RVmodel::print(std::ostream& out) const
{
    // output precision
    out.setf(ios::fixed,ios::floatfield);
    out.precision(8);

    if (data._multi)
    {
        out << stellar_jitter << '\t';
        for (int j = 0; j < jitters.size(); j++)
            out << jitters[j] << '\t';
    }
    else
        out << jitter << '\t';

    if (jitter_propto_indicator)
        out << jitter_propto_indicator_slope << '\t';

    if(trend)
    {
        out.precision(15);
        if (degree >= 1) out << slope << '\t';
        if (degree >= 2) out << quadr << '\t';
        if (degree == 3) out << cubic << '\t';
        out.precision(8);
    }
        
    if (data._multi){
        for(int j=0; j<offsets.size(); j++){
            out << offsets[j] << '\t';
        }
    }

    if(indicator_correlations){
        for (int j = 0; j < data.number_indicators; j++)
        {
            out << betas[j] << '\t';
        }
    }
    
    if(known_object){ // KO mode!
        for (auto P: KO_P)     out << P << "\t";
        for (auto K: KO_K)     out << K << "\t";
        for (auto phi: KO_phi) out << phi << "\t";
        for (auto e: KO_e)     out << e << "\t";
        for (auto w: KO_w)     out << w << "\t";
    }

    if(transiting_planet){
        for (auto P: TR_P)   out << P  << "\t";
        for (auto K: TR_K)   out << K  << "\t";
        for (auto Tc: TR_Tc) out << Tc << "\t";
        for (auto e: TR_e)   out << e  << "\t";
        for (auto w: TR_w)   out << w  << "\t";
    }

    if (apodized_keplerians)
    {
        for (auto P: AK_P)     out << P   << "\t";
        for (auto K: AK_K)     out << K   << "\t";
        for (auto phi: AK_phi) out << phi << "\t";
        for (auto e: AK_e)     out << e   << "\t";
        for (auto w: AK_w)     out << w   << "\t";
        for (auto tau: AK_tau) out << tau << "\t";
        for (auto t0: AK_t0)   out << t0  << "\t";
    }

    planets.print(out);

    out << staleness << '\t';

    if (studentt)
        out << nu << '\t';

    out << background;

    #if DEBUG
    std::cout << std::endl << "print finished" << std::endl;
    #endif
}


string RVmodel::description() const
{
    string desc;
    string sep = "   ";

    if (data._multi)
    {
        desc += "stellar_jitter" + sep;
        for(int j=0; j<jitters.size(); j++)
           desc += "jitter" + std::to_string(j+1) + sep;
    }
    else
        desc += "jitter" + sep;

    if (jitter_propto_indicator)
        desc += "jitter_slope" + sep;

    if(trend)
    {
        if (degree >= 1) desc += "slope" + sep;
        if (degree >= 2) desc += "quadr" + sep;
        if (degree == 3) desc += "cubic" + sep;
    }


    if (data._multi){
        for(unsigned j=0; j<offsets.size(); j++)
            desc += "offset" + std::to_string(j+1) + sep;
    }

    if (indicator_correlations)
    {
        for (int j = 0; j < data.number_indicators; j++)
        {
            desc += "beta" + std::to_string(j + 1) + sep;
        }
    }

    if(known_object) { // KO mode!
        for (int i = 0; i < n_known_object; i++) desc += "KO_P" + std::to_string(i+1) + sep;
        for (int i = 0; i < n_known_object; i++) desc += "KO_K" + std::to_string(i+1) + sep;
        for (int i = 0; i < n_known_object; i++) desc += "KO_phi" + std::to_string(i+1) + sep;
        for (int i = 0; i < n_known_object; i++) desc += "KO_ecc" + std::to_string(i+1) + sep;
        for (int i = 0; i < n_known_object; i++) desc += "KO_w" + std::to_string(i+1) + sep;
    }

    if(transiting_planet) {
        for (int i = 0; i < n_transiting_planet; i++) desc += "TR_P" + std::to_string(i+1) + sep;
        for (int i = 0; i < n_transiting_planet; i++) desc += "TR_K" + std::to_string(i+1) + sep;
        for (int i = 0; i < n_transiting_planet; i++) desc += "TR_Tc" + std::to_string(i+1) + sep;
        for (int i = 0; i < n_transiting_planet; i++) desc += "TR_ecc" + std::to_string(i+1) + sep;
        for (int i = 0; i < n_transiting_planet; i++) desc += "TR_w" + std::to_string(i+1) + sep;
    }

    if (apodized_keplerians) {
        for (int i = 0; i < n_apodized_keplerians; i++) desc += "AK_P" + std::to_string(i+1) + sep;
        for (int i = 0; i < n_apodized_keplerians; i++) desc += "AK_K" + std::to_string(i+1) + sep;
        for (int i = 0; i < n_apodized_keplerians; i++) desc += "AK_phi" + std::to_string(i+1) + sep;
        for (int i = 0; i < n_apodized_keplerians; i++) desc += "AK_ecc" + std::to_string(i+1) + sep;
        for (int i = 0; i < n_apodized_keplerians; i++) desc += "AK_w" + std::to_string(i+1) + sep;
        for (int i = 0; i < n_apodized_keplerians; i++) desc += "AK_tau" + std::to_string(i+1) + sep;
        for (int i = 0; i < n_apodized_keplerians; i++) desc += "AK_t0" + std::to_string(i+1) + sep;
    }

    desc += "ndim" + sep + "maxNp" + sep;
    if(false) // hyperpriors
        desc += "muP" + sep + "wP" + sep + "muK";

    desc += "Np" + sep;

    int maxpl = planets.get_max_num_components();
    if (maxpl > 0) {
        for(int i = 0; i < maxpl; i++) desc += "P" + std::to_string(i+1) + sep;
        for(int i = 0; i < maxpl; i++) desc += "K" + std::to_string(i+1) + sep;
        for(int i = 0; i < maxpl; i++) desc += "phi" + std::to_string(i+1) + sep;
        for(int i = 0; i < maxpl; i++) desc += "ecc" + std::to_string(i+1) + sep;
        for(int i = 0; i < maxpl; i++) desc += "w" + std::to_string(i+1) + sep;
    }

    desc += "staleness" + sep;
    if (studentt)
        desc += "nu" + sep;
    
    desc += "vsys";

    return desc;
}

/**
 * Save the options of the current model in a INI file.
 * 
*/
void RVmodel::save_setup() {
	std::fstream fout("kima_model_setup.txt", std::ios::out);
    fout << std::boolalpha << std::fixed;
    fout.precision(15);

    fout << "; " << timestamp() << endl << endl;

    fout << "[kima]" << endl;

    fout << "model: " << "RVmodel" << endl << endl;
    fout << "fix: " << fix << endl;
    fout << "npmax: " << npmax << endl << endl;

    fout << "hyperpriors: " << false << endl;
    fout << "trend: " << trend << endl;
    fout << "degree: " << degree << endl;
    fout << "multi_instrument: " << data._multi << endl;
    fout << "known_object: " << known_object << endl;
    fout << "n_known_object: " << n_known_object << endl;
    fout << "transiting_planet: " << transiting_planet << endl;
    fout << "n_transiting_planet: " << n_transiting_planet << endl;
    fout << "apodized_keplerians: " << apodized_keplerians << endl;
    fout << "n_apodized_keplerians: " << n_apodized_keplerians << endl;
    fout << "studentt: " << studentt << endl;
    fout << "indicator_correlations: " << indicator_correlations << endl;
    fout << "jitter_propto_indicator: " << jitter_propto_indicator << endl;
    fout << "jitter_propto_indicator_index: " << jitter_propto_indicator_index << endl;
    fout << endl;

    fout << endl;

    fout << "[data]" << endl;
    fout << "file: " << data._datafile << endl;
    fout << "units: " << data._units << endl;
    fout << "skip: " << data._skip << endl;
    fout << "multi: " << data._multi << endl;

    fout << "files: ";
    for (auto f: data._datafiles)
        fout << f << ",";
    fout << endl;

    fout << "indicators: ";
    for (auto n: data._indicator_names)
        fout << n << ",";
    fout << endl;

    fout << "M0_epoch: " << data.M0_epoch << endl;

    fout << endl;

    fout << "[priors.general]" << endl;
    fout << "Cprior: " << *Cprior << endl;
    fout << "Jprior: " << *Jprior << endl;
    if (data._multi)
        fout << "stellar_jitter_prior: " << *stellar_jitter_prior << endl;
    if (jitter_propto_indicator)
        fout << "jitter_slope_prior: " << *jitter_slope_prior << endl;

    if (trend){
        if (degree >= 1) fout << "slope_prior: " << *slope_prior << endl;
        if (degree >= 2) fout << "quadr_prior: " << *quadr_prior << endl;
        if (degree == 3) fout << "cubic_prior: " << *cubic_prior << endl;
    }

    if (data._multi) {
        fout << "offsets_prior: " << *offsets_prior << endl;
        int i = 0;
        for (auto &p : individual_offset_prior) {
            fout << "individual_offset_prior[" << i << "]: " << *p << endl;
            i++;
        }
    }

    if (indicator_correlations)
        fout << "beta_prior: " << *beta_prior << endl;

    if (studentt)
        fout << "nu_prior: " << *nu_prior << endl;

    if (planets.get_max_num_components()>0){
        auto conditional = planets.get_conditional_prior();

        fout << endl << "[priors.planets]" << endl;
        fout << "Pprior: " << *conditional->Pprior << endl;
        fout << "Kprior: " << *conditional->Kprior << endl;
        fout << "eprior: " << *conditional->eprior << endl;
        fout << "phiprior: " << *conditional->phiprior << endl;
        fout << "wprior: " << *conditional->wprior << endl;
    }

    if (known_object) {
        fout << endl << "[priors.known_object]" << endl;
        for (int i = 0; i < n_known_object; i++)
        {
            fout << "Pprior_" << i << ": " << *KO_Pprior[i] << endl;
            fout << "Kprior_" << i << ": " << *KO_Kprior[i] << endl;
            fout << "eprior_" << i << ": " << *KO_eprior[i] << endl;
            fout << "phiprior_" << i << ": " << *KO_phiprior[i] << endl;
            fout << "wprior_" << i << ": " << *KO_wprior[i] << endl;
        }
    }

    if (transiting_planet) {
        fout << endl << "[priors.transiting_planet]" << endl;
        for (int i = 0; i < n_transiting_planet; i++)
        {
            fout << "Pprior_" << i << ": " << *TR_Pprior[i] << endl;
            fout << "Kprior_" << i << ": " << *TR_Kprior[i] << endl;
            fout << "eprior_" << i << ": " << *TR_eprior[i] << endl;
            fout << "Tcprior_" << i << ": " << *TR_Tcprior[i] << endl;
            fout << "wprior_" << i << ": " << *TR_wprior[i] << endl;
        }
    }

    if (apodized_keplerians) {
        fout << endl << "[priors.apodized_keplerians]" << endl;
        for (int i = 0; i < n_apodized_keplerians; i++)
        {
            fout << "Pprior_" << i << ": " << *AK_Pprior[i] << endl;
            fout << "Kprior_" << i << ": " << *AK_Kprior[i] << endl;
            fout << "eprior_" << i << ": " << *AK_eprior[i] << endl;
            fout << "phiprior_" << i << ": " << *AK_phiprior[i] << endl;
            fout << "wprior_" << i << ": " << *AK_wprior[i] << endl;
            fout << "tauprior_" << i << ": " << *AK_tauprior[i] << endl;
            fout << "t0prior_" << i << ": " << *AK_t0prior[i] << endl;
        }
    }

    fout << endl;
	fout.close();

    #if DEBUG
    std::cout << std::endl << "kima_model_setup.txt saved" << std::endl;
    #endif
}


using distribution = std::shared_ptr<DNest4::ContinuousDistribution>;

auto RVMODEL_DOC = R"D(
Implements a sum-of-Keplerians model where the number of Keplerians can be free.

Args:
    fix (bool):
        whether the number of Keplerians should be fixed
    npmax (int):
        maximum number of Keplerians
    data (RVdata):
        the RV data
)D";

class RVmodel_publicist : public RVmodel
{
    public:
        using RVmodel::trend;
        using RVmodel::degree;
        using RVmodel::studentt;
        using RVmodel::star_mass;
        using RVmodel::enforce_stability;
        using RVmodel::indicator_correlations;
        using RVmodel::jitter_propto_indicator;
        using RVmodel::jitter_propto_indicator_index;
        using RVmodel::optimize_equal_times;
        using RVmodel::marginalise_C;
};


NB_MODULE(RVmodel, m) {
    // bind ConditionalPrior so it can be returned
    bind_KeplerianConditionalPrior(m);

    nb::class_<RVmodel>(m, "RVmodel", "")
        .def(nb::init<bool&, int&, RVdata&>(), "fix"_a, "npmax"_a, "data"_a, RVMODEL_DOC)
        //
        .def("get_log_likelihood", &RVmodel::get_log_likelihood)
        // 
        .def_rw("directory", &RVmodel::directory,
                "directory where the model ran")
        // 
        .def_rw("fix", &RVmodel::fix, "whether the number of Keplerians is fixed")
        .def_rw("npmax", &RVmodel::npmax, "maximum number of Keplerians")
        .def_ro("data", &RVmodel::data, "the RV dataset")

        //
        .def_rw("trend", &RVmodel_publicist::trend,
                "whether the model includes a polynomial trend")
        .def_rw("degree", &RVmodel_publicist::degree,
                "degree of the polynomial trend")

        .def_rw("studentt", &RVmodel_publicist::studentt,
                "use a Student-t distribution for the likelihood (instead of Gaussian)")

        // KO mode
        .def("set_known_object", &RVmodel::set_known_object)
        .def_prop_ro("known_object", [](RVmodel &m) { return m.get_known_object(); },
                     "whether the model includes (better) known extra Keplerian curve(s)")
        .def_prop_ro("n_known_object", [](RVmodel &m) { return m.get_n_known_object(); },
                     "how many known objects")


        // transiting planets
        .def("set_transiting_planet", &RVmodel::set_transiting_planet)
        .def_prop_ro("transiting_planet", [](RVmodel &m) { return m.get_transiting_planet(); },
                     "whether the model includes transiting planet(s)")
        .def_prop_ro("n_transiting_planet", [](RVmodel &m) { return m.get_n_transiting_planet(); },
                     "how many transiting planets")


        // apodized Keplerians
        .def("set_apodized_keplerians", &RVmodel::set_apodized_keplerians)
        .def_prop_ro("apodized_keplerians", [](RVmodel &m) { return m.get_apodized_keplerians(); },
                     "whether the model includes apodized Keplerian(s)")
        .def_prop_ro("n_apodized_keplerians", [](RVmodel &m) { return m.get_n_apodized_keplerians(); },
                     "how many apodized Keplerians")


        //
        .def_rw("star_mass", &RVmodel_publicist::star_mass,
                "stellar mass [Msun]")
        .def_rw("enforce_stability", &RVmodel_publicist::enforce_stability, 
                "whether to enforce AMD-stability")
        
        //
        .def_rw("indicator_correlations", &RVmodel_publicist::indicator_correlations, 
                "include in the model linear correlations with indicators")
        
        // 
        .def_rw("jitter_propto_indicator", &RVmodel_publicist::jitter_propto_indicator, 
                "docs")
        .def_rw("jitter_propto_indicator_index", &RVmodel_publicist::jitter_propto_indicator_index, 
                "docs")

        .def_rw("optimize_equal_times", &RVmodel_publicist::optimize_equal_times, "docs")

        .def_rw("marginalise_C", &RVmodel_publicist::marginalise_C, 
                "Analytically marginalise the systemic velocity")

        // to un/pickle RVmodel
        .def("__getstate__", [](const RVmodel &m) { return std::make_tuple(m.fix, m.npmax, m.data); })
        .def("__setstate__", 
             [](RVmodel &m, const std::tuple<bool, int, RVdata&> &state)
             {
                new (&m) RVmodel(std::get<0>(state), std::get<1>(state), std::get<2>(state));
             })


        // priors
        .def_prop_rw("Cprior",
            [](RVmodel &m) { return m.Cprior; },
            [](RVmodel &m, distribution &d) { m.Cprior = d; },
            "Prior for the systemic velocity")

        .def_prop_rw("Jprior",
            [](RVmodel &m) { return m.Jprior; },
            [](RVmodel &m, distribution &d) { m.Jprior = d; },
            "Prior for the extra white noise (jitter)")
        .def_prop_rw("stellar_jitter_prior",
            [](RVmodel &m) { return m.stellar_jitter_prior; },
            [](RVmodel &m, distribution &d) { m.stellar_jitter_prior = d; },
            "Prior for the stellar jitter (common to all instruments)")

        .def_prop_rw("slope_prior",
            [](RVmodel &m) { return m.slope_prior; },
            [](RVmodel &m, distribution &d) { m.slope_prior = d; },
            "Prior for the slope")
        .def_prop_rw("quadr_prior",
            [](RVmodel &m) { return m.quadr_prior; },
            [](RVmodel &m, distribution &d) { m.quadr_prior = d; },
            "Prior for the quadratic coefficient of the trend")
        .def_prop_rw("cubic_prior",
            [](RVmodel &m) { return m.cubic_prior; },
            [](RVmodel &m, distribution &d) { m.cubic_prior = d; },
            "Prior for the cubic coefficient of the trend")

        .def_prop_rw("offsets_prior",
            [](RVmodel &m) { return m.offsets_prior; },
            [](RVmodel &m, distribution &d) { m.offsets_prior = d; },
            "Common prior for the between-instrument offsets")
        .def_prop_rw("individual_offset_prior",
            [](RVmodel &m) { return m.individual_offset_prior; },
            [](RVmodel &m, std::vector<distribution>& vd) { m.individual_offset_prior = vd; },
            "Common prior for the between-instrument offsets")

        .def_prop_rw("beta_prior",
            [](RVmodel &m) { return m.beta_prior; },
            [](RVmodel &m, distribution &d) { m.beta_prior = d; },
            "(Common) prior for the activity indicator coefficients")

        .def_prop_rw("nu_prior",
            [](RVmodel &m) { return m.nu_prior; },
            [](RVmodel &m, distribution &d) { m.nu_prior = d; },
            "Prior for the degrees of freedom of the Student-t likelihood")

        // known object priors
        // ? should these setters check if known_object is true?
        .def_prop_rw("KO_Pprior",
                     [](RVmodel &m) { return m.KO_Pprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.KO_Pprior = vd; },
                     "Prior for KO orbital period")
        .def_prop_rw("KO_Kprior",
                     [](RVmodel &m) { return m.KO_Kprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.KO_Kprior = vd; },
                     "Prior for KO semi-amplitude")
        .def_prop_rw("KO_eprior",
                     [](RVmodel &m) { return m.KO_eprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.KO_eprior = vd; },
                     "Prior for KO eccentricity")
        .def_prop_rw("KO_wprior",
                     [](RVmodel &m) { return m.KO_wprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.KO_wprior = vd; },
                     "Prior for KO argument of periastron")
        .def_prop_rw("KO_phiprior",
                     [](RVmodel &m) { return m.KO_phiprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.KO_phiprior = vd; },
                     "Prior for KO mean anomaly(ies)")

        // transiting planet priors
        // ? should these setters check if transiting_planet is true?
        .def_prop_rw("TR_Pprior",
                     [](RVmodel &m) { return m.TR_Pprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.TR_Pprior = vd; },
                     "Prior for TR orbital period")
        .def_prop_rw("TR_Kprior",
                     [](RVmodel &m) { return m.TR_Kprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.TR_Kprior = vd; },
                     "Prior for TR semi-amplitude")
        .def_prop_rw("TR_eprior",
                     [](RVmodel &m) { return m.TR_eprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.TR_eprior = vd; },
                     "Prior for TR eccentricity")
        .def_prop_rw("TR_wprior",
                     [](RVmodel &m) { return m.TR_wprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.TR_wprior = vd; },
                     "Prior for TR argument of periastron")
        .def_prop_rw("TR_Tcprior",
                     [](RVmodel &m) { return m.TR_Tcprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.TR_Tcprior = vd; },
                     "Prior for TR mean anomaly(ies)")

        // apodized Keplerian priors
        .def_prop_rw("AK_Pprior",
                     [](RVmodel &m) { return m.AK_Pprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.AK_Pprior = vd; },
                     "Prior for AK orbital period")
        .def_prop_rw("AK_Kprior",
                     [](RVmodel &m) { return m.AK_Kprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.AK_Kprior = vd; },
                     "Prior for AK semi-amplitude")
        .def_prop_rw("AK_eprior",
                     [](RVmodel &m) { return m.AK_eprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.AK_eprior = vd; },
                     "Prior for AK eccentricity")
        .def_prop_rw("AK_wprior",
                     [](RVmodel &m) { return m.AK_wprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.AK_wprior = vd; },
                     "Prior for AK argument of periastron")
        .def_prop_rw("AK_phiprior",
                     [](RVmodel &m) { return m.AK_phiprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.AK_phiprior = vd; },
                     "Prior for AK mean anomaly(ies)")
        .def_prop_rw("AK_tauprior",
                     [](RVmodel &m) { return m.AK_tauprior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.AK_tauprior = vd; },
                     "Prior for AK apodization widths τ (days)")
        .def_prop_rw("AK_t0prior",
                     [](RVmodel &m) { return m.AK_t0prior; },
                     [](RVmodel &m, std::vector<distribution>& vd) { m.AK_t0prior = vd; },
                     "Prior for AK center of apodizing windows (days)")


        .def("set_loguniform_prior_Np", &RVmodel::set_loguniform_prior_Np)

        // conditional object
        .def_prop_rw("conditional",
                     [](RVmodel &m) { return m.get_conditional_prior(); },
                     [](RVmodel &m, KeplerianConditionalPrior& c) { /* does nothing */ });
}