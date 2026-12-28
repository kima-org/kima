#include "RVGAIAmodel.h"

using namespace std;
// using namespace Eigen;
using namespace DNest4;
using namespace nijenhuis;
using namespace brandt;
using namespace MassConv;

#define TIMING false

const double halflog2pi = 0.5*log(2.*M_PI);
const double daytoyear = 1/365.25;
const double daytoyear2 = 1/(365.25*365.25);
const double daytoyear3 = 1/(365.25*365.25*365.25);
const double yeartoday = 365.25;


void RVGAIAmodel::initialize_from_data(RVdata& RV_data, GAIAdata& GAIA_data)
{   
    offsets.resize(RV_data.number_instruments - 1);
    jitters.resize(RV_data.number_instruments);
    betas.resize(RV_data.number_indicators);
    individual_offset_prior.resize(RV_data.number_instruments - 1);
    
    // resize GAIA model vector
    mu_GAIA.resize(GAIA_data.N());
    
    // resize RV model vector
    mu_RV.resize(RV_data.N());

    // set default conditional priors that depend on data
    auto conditional = planets.get_conditional_prior();
    conditional->set_default_priors(GAIA_data, RV_data);
}

std::vector<RVGAIAmodel::distribution> RVGAIAmodel::baseline_priors() const
{
    std::vector<distribution> p = {da_prior, dd_prior, mua_prior, mud_prior};
    if (acceleration) {
        p.push_back(accela_prior);
        p.push_back(acceld_prior);
        if (jerk) {
            p.push_back(jerka_prior);
            p.push_back(jerkd_prior);
        }
    }
    return p;
}

// row i of the design matrix of the linear astrometric baseline parameters
// (the parallax term is NOT included)
void RVGAIAmodel::baseline_design_row(size_t i, double* x) const
{
    const double dt = GAIA_data.t[i] - GAIA_data.M0_epoch;
    double s, c;
    sincos(GAIA_data.psi[i], &s, &c);

    size_t k = 0;
    x[k++] = s;                       // da
    x[k++] = c;                       // dd
    x[k++] = daytoyear * dt * s;      // mua
    x[k++] = daytoyear * dt * c;      // mud
    if (acceleration) {
        const double a = daytoyear2 * dt * dt / 2.0;
        x[k++] = a * s;               // accela
        x[k++] = a * c;               // acceld
        if (jerk) {
            const double j = daytoyear3 * dt * dt * dt / 6.0;
            x[k++] = j * s;           // jerka
            x[k++] = j * c;           // jerkd
        }
    }
}

namespace {
// Conditional posterior of beta in  r = X beta + eps,  beta ~ N(m, diag(sig^2)),  eps ~ N(0, diag(1/ivar))
std::pair<Eigen::VectorXd, Eigen::MatrixXd>
conditional_gaussian(const Eigen::MatrixXd& X, const Eigen::VectorXd& r, const Eigen::VectorXd& ivar,
                     const Eigen::VectorXd& m, const Eigen::VectorXd& sig)
{
    const Eigen::Index p = X.cols();
    Eigen::MatrixXd XtD = X.transpose() * ivar.asDiagonal();
    Eigen::MatrixXd A = XtD * X;
    Eigen::VectorXd rhs = XtD * r;
    for (Eigen::Index i = 0; i < p; i++) {
        A(i, i) += 1.0 / (sig(i) * sig(i));
        rhs(i)  += m(i) / (sig(i) * sig(i));
    }
    Eigen::LLT<Eigen::MatrixXd> llt(A);
    Eigen::MatrixXd cov = llt.solve(Eigen::MatrixXd::Identity(p, p));
    return {cov * rhs, cov};
}
}

void RVGAIAmodel::set_baseline_model(size_t n)
{
    n_baseline_params = n;
    if (n==5){
        acceleration = false;
        jerk = false;
    }
    else if (n==7){
        acceleration = true;
        jerk = false;
    }
    else if (n==9){
        acceleration = true;
        jerk = true;
    }
    else {
        throw std::logic_error("When setting an astrometric baseline solution please choose one of 5 (standard), 7 (+ acceleration) or 9 (+ jerk) for the number of parameters.");
    }
}

void RVGAIAmodel::set_scan_dep_signal(size_t n)
{
    scan_dep_signal = true;
    n_scan_dep_components = n;

    Ak.resize(n);
    thetak.resize(n);

    Ak_prior.resize(n);
    thetak_prior.resize(n);
}

void RVGAIAmodel::set_known_object(size_t n)
{
    known_object = true;
    n_known_object = n;

    KO_in_astrometry.assign(n, true);

    KO_Pprior.resize(n);
    KO_aprior.resize(n);
    KO_eprior.resize(n);
    KO_phiprior.resize(n);
    KO_wprior.resize(n);
    KO_cosiprior.resize(n);
    KO_Wprior.resize(n);

    KO_P.resize(n);
    KO_a.resize(n);
    KO_e.resize(n);
    KO_phi.resize(n);
    KO_w.resize(n);
    KO_cosi.resize(n);
    KO_W.resize(n);

    // KO_Mints.resize(n);
}


void RVGAIAmodel::set_transiting_planet(size_t n)
{
    transiting_planet = true;
    n_transiting_planet = n;
    // planet_perturb_prob = 0.5;
    // jitKO_perturb_prob = 0.3;

    TR_Pprior.resize(n);
    TR_aprior.resize(n);
    TR_eprior.resize(n);
    TR_Tcprior.resize(n);
    TR_wprior.resize(n);
    TR_cosiprior.resize(n);
    TR_Wprior.resize(n);

    TR_P.resize(n);
    TR_a.resize(n);
    TR_e.resize(n);
    TR_Tc.resize(n);
    TR_w.resize(n);
    TR_cosi.resize(n);
    TR_W.resize(n);
}

/* set default priors if the user didn't change them */

void RVGAIAmodel::setPriors()  // BUG: should be done by only one thread!
{   
    
    betaprior = make_prior<Gaussian>(0, 1);

    if (!Cprior) {
        if (marginalise_C)
            Cprior = make_prior<Gaussian>(RV_data.get_RV_mean(), RV_data.get_RV_span());
        else
            Cprior = make_prior<Uniform>(RV_data.get_RV_min(), RV_data.get_RV_max());
    }

    if (!J_RV_prior)
        J_RV_prior = make_prior<ModifiedLogUniform>(
            min(1.0, 0.1*RV_data.get_max_RV_span()), 
            RV_data.get_max_RV_span()
        );
    
    if (!J_GAIA_prior)
        J_GAIA_prior = make_prior<ModifiedLogUniform>(0.01,10.);

    // if (!star_mass_prior)
    //     star_mass_prior = make_prior<Gaussian>(1.0,0.5);
    
    if (trend){
        if (degree == 0)
            throw std::logic_error("trend=true but degree=0");
        if (degree > 3)
            throw std::range_error("can't go higher than 3rd degree trends");
        if (degree >= 1 && !slope_prior)
            slope_prior = make_prior<Gaussian>( 0.0, pow(10, RV_data.get_trend_magnitude(1)) );
        if (degree >= 2 && !quadr_prior)
            quadr_prior = make_prior<Gaussian>( 0.0, pow(10, RV_data.get_trend_magnitude(2)) );
        if (degree == 3 && !cubic_prior)
            cubic_prior = make_prior<Gaussian>( 0.0, pow(10, RV_data.get_trend_magnitude(3)) );
    }

    // if offsets_prior is not (re)defined, assume a default
    if (RV_data._multi && !offsets_prior)
        offsets_prior = make_prior<Uniform>( -RV_data.get_RV_span(), RV_data.get_RV_span() );

    for (size_t j = 0; j < RV_data.number_instruments - 1; j++)
    {
        // if individual_offset_prior is not (re)defined, assume a offsets_prior
        if (!individual_offset_prior[j])
            individual_offset_prior[j] = offsets_prior;
    }
    
    if (!da_prior)
        da_prior = make_prior<Gaussian>(0.0,pow(10,0));
    if (!dd_prior)
        dd_prior = make_prior<Gaussian>(0.0,pow(10,0));
    if (!mua_prior)
        mua_prior = make_prior<Gaussian>(0.0,pow(10,2));
    if (!mud_prior)
        mud_prior = make_prior<Gaussian>(0.0,pow(10,2));
    if (!plx_prior)
        plx_prior = make_prior<LogUniform>(1.,100.);
    if (acceleration) {
        if (!accela_prior)
            accela_prior = make_prior<Gaussian>(0.0,2);
        if (!acceld_prior)
            acceld_prior = make_prior<Gaussian>(0.0,2);
        if (jerk) {
            if (!jerka_prior)
                jerka_prior = make_prior<Gaussian>(0.0,10);
            if (!jerkd_prior)
                jerkd_prior = make_prior<Gaussian>(0.0,10);
        }
    }

    if ((marginalise_baseline || marginalise_C) && studentt)
        throw std::runtime_error("marginalisation is only implemented for the Gaussian likelihood");

    auto must_be_gaussian = [](const distribution& pr, const char* name) {
        auto bare_ptr = pr.get();
        if (typeid(*bare_ptr) != typeid(Gaussian))
            throw std::runtime_error(std::string(name) + " must be Gaussian when marginalising");
    };
    if (marginalise_C)
        must_be_gaussian(Cprior, "Cprior");
    if (marginalise_baseline)
        for (auto& pr : baseline_priors())
            must_be_gaussian(pr, "da/dd/mua/mud/accel/jerk priors");

        
    if (known_object) { // KO mode!
        // if (n_known_object == 0) cout << "Warning: `known_object` is true, but `n_known_object` is set to 0";
        for (int i = 0; i < n_known_object; i++){
            if (!KO_Pprior[i] || !KO_aprior[i] || !KO_eprior[i] || !KO_phiprior[i] || !KO_wprior[i] || !KO_cosiprior[i] || !KO_Wprior[i])
            {
                std::string p = "KO_Pprior, KO_aprior, KO_eprior, KO_phiprior, KO_wprior, KO_cosiprior, KO_Wprior";
                std::string msg = "When known_object=true, must set priors for each of " + p;
                throw std::logic_error(msg);
            }
        }
    }

    if (transiting_planet) {
        for (size_t i = 0; i < n_transiting_planet; i++) {
            if (!TR_Pprior[i] || !TR_aprior[i] || !TR_eprior[i] || !TR_Tcprior[i] || !TR_wprior[i] || !TR_cosiprior[i] || !TR_Wprior[i])
            {
                std::string p = "TR_Pprior, TR_aprior, TR_eprior, TR_Tcprior, TR_wprior, TR_cosiprior, TR_Wprior";
                std::string msg = "When transiting_planet=true, must set priors for each of " + p;
                throw std::logic_error(msg);
            }
        }
    }

    if (studentt)
    {
        nu_GAIA_prior = make_prior<LogUniform>(2, 1000);
        nu_RV_prior = make_prior<LogUniform>(2, 1000);
    }

}


void RVGAIAmodel::from_prior(RNG& rng)
{
    // preliminaries
    setPriors();
    save_setup();

    planets.from_prior(rng);
    // planets.consolidate_diff();
    
    
    jitter_GAIA = J_GAIA_prior->generate(rng);

    if (scan_dep_signal)
    {
        for (int i=0; i<n_scan_dep_components; i++){
            Ak[i] = Ak_prior[i]->generate(rng);
            thetak[i] = thetak_prior[i]->generate(rng);
        }
    }
    
    if (marginalise_C)
        background = 0.0;
    else
        background = Cprior->generate(rng);
    
    if (marginalise_baseline) {
        da = dd = mua = mud = 0.0;
        accela = acceld = jerka = jerkd = 0.0;
    }
    else {
        da = da_prior->generate(rng);
        dd = dd_prior->generate(rng);
        mua = mua_prior->generate(rng);
        mud = mud_prior->generate(rng);
        if (acceleration) {
            accela = accela_prior->generate(rng);
            acceld = acceld_prior->generate(rng);
            if (jerk) {
                jerka = jerka_prior->generate(rng);
                jerkd = jerkd_prior->generate(rng);
            }
        }
    }
    plx = plx_prior->generate(rng);
    
    if(RV_data._multi)
    {
        for(int i=0; i<offsets.size(); i++)
            offsets[i] = individual_offset_prior[i]->generate(rng);
        for(int i=0; i<jitters.size(); i++)
            jitters[i] = J_RV_prior->generate(rng);
    }
    else
    {
        jitter_RV = J_RV_prior->generate(rng);
    }
    
    if(trend)
    {
        if (degree >= 1) slope = slope_prior->generate(rng);
        if (degree >= 2) quadr = quadr_prior->generate(rng);
        if (degree == 3) cubic = cubic_prior->generate(rng);
    }
    
    if (indicator_correlations)
    {
        for (int i = 0; i < RV_data.number_indicators; i++)
            betas[i] = betaprior->generate(rng);
    }
    
    if (known_object) { // KO mode!

        for (int i=0; i<n_known_object; i++){
            KO_P[i] = KO_Pprior[i]->generate(rng);
            KO_a[i] = KO_aprior[i]->generate(rng);
            KO_e[i] = KO_eprior[i]->generate(rng);
            KO_phi[i] = KO_phiprior[i]->generate(rng);
            KO_w[i] = KO_wprior[i]->generate(rng);
            KO_cosi[i] = KO_cosiprior[i]->generate(rng);
            KO_W[i] = KO_Wprior[i]->generate(rng);
        }
    }

    if (transiting_planet) {
        for (int i = 0; i < n_transiting_planet; i++)
        {
            TR_P[i] = TR_Pprior[i]->generate(rng);
            TR_a[i] = TR_aprior[i]->generate(rng);
            TR_e[i] = TR_eprior[i]->generate(rng);
            TR_Tc[i] = TR_Tcprior[i]->generate(rng);
            TR_w[i] = TR_wprior[i]->generate(rng);
            TR_cosi[i] = TR_cosiprior[i]->generate(rng);
            TR_W[i] = TR_Wprior[i]->generate(rng);
        }
    }

    // get_interior_masses();

    if (studentt)
    {
        nu_GAIA = nu_GAIA_prior->generate(rng);
        nu_RV = nu_RV_prior->generate(rng);
    }

    calculate_mu();

}

/**
 * @brief Calculate the full model
 * 
*/
void RVGAIAmodel::calculate_mu()
{

    // Get the epochs from the data
    size_t N_RV = RV_data.N();
    size_t N_GAIA = GAIA_data.N();
//     const vector<double>& t = data.get_t();
//     const vector<double>& psi = data.get_psi();
//     const vector<double>& pf = data.get_pf();

    // Update or from scratch?
    bool update = false;
    // bool update = (planets.get_added().size() < planets.get_components().size()) &&
    //         (staleness <= 10);

    // Get the components
    const vector< vector<double> >& components = (update)?(planets.get_added()):
                (planets.get_components());
    // at this point, components has:
    //  if updating: only the added planets' parameters
    //  if from scratch: all the planets' parameters

    // Zero the signal
    if(!update) // not updating, means recalculate everything
    {
        mu_GAIA.assign(mu_GAIA.size(), 0.);
        mu_RV.assign(mu_RV.size(), background);
        
        staleness = 0;
        
        for(size_t i=0; i<N_GAIA; i++)
        {
            mu_GAIA[i] += (da + mua * daytoyear * (GAIA_data.t[i]-GAIA_data.M0_epoch)) * sin(GAIA_data.psi[i]) + (dd + mud * daytoyear * (GAIA_data.t[i]-GAIA_data.M0_epoch)) * cos(GAIA_data.psi[i]) + plx*GAIA_data.pf[i];
            if (acceleration){
                mu_GAIA[i] += (accela * daytoyear2 * pow((GAIA_data.t[i]-GAIA_data.M0_epoch),2) / 2) * sin(GAIA_data.psi[i]) + (acceld * daytoyear2 * pow((GAIA_data.t[i]-GAIA_data.M0_epoch),2) / 2) * cos(GAIA_data.psi[i]);
                if (jerk){
                    mu_GAIA[i] += (jerka * daytoyear3 * pow((GAIA_data.t[i]-GAIA_data.M0_epoch),3) / 6) * sin(GAIA_data.psi[i]) + (jerkd * daytoyear3 * pow((GAIA_data.t[i]-GAIA_data.M0_epoch),3) / 6) * cos(GAIA_data.psi[i]);
                }
            }
        }
        
        if(trend)
        {
            double tmid = RV_data.get_t_middle();
            for(size_t i=0; i<N_RV; i++)
            {
                mu_RV[i] += slope * (RV_data.t[i] - tmid) +
                         quadr * pow(RV_data.t[i] - tmid, 2) +
                         cubic * pow(RV_data.t[i] - tmid, 3);
            }
        }

        if(RV_data._multi)
        {
            for(size_t j=0; j<offsets.size(); j++)
            {
                for(size_t i=0; i<N_RV; i++)
                {
                    if (RV_data.obsi[i] == j+1) { mu_RV[i] += offsets[j]; }
                }
            }
        }

        if(indicator_correlations)
        {
            for(size_t i=0; i<N_RV; i++)
            {
                for(size_t j = 0; j < RV_data.number_indicators; j++)
                   mu_RV[i] += betas[j] * RV_data.actind[j][i];
            }   
        }

        if (known_object) { // KO mode!
            add_known_object();
        }

        if (scan_dep_signal) {
            for (int j=0; j<n_scan_dep_components; j++){
                for(size_t i=0; i<mu_GAIA.size(); i++){
                    mu_GAIA[i] += Ak[j] * cos((j*2 + 3)*(GAIA_data.psi[i] - thetak[j]));
                }
            }
        }

        if (transiting_planet) {
            add_transiting_planet();
        }
    }
    else // just updating (adding) planets
        staleness++;


    #if TIMING
    auto begin = std::chrono::high_resolution_clock::now();  // start timing
    #endif


    double P, M, phi, ecc, omega, Omega, cosi, a0, K, Mint;
    double A, B, F, G; //, X, Y;
    for(size_t j=0; j<components.size(); j++)
    {
        P = components[j][0];
        phi = components[j][1];
        ecc = components[j][2];
        a0 = components[j][3];
        omega = components[j][4];
        cosi = components[j][5];
        Omega = components[j][6];

        // Mint = Mints[j];
        
        // K = MassConv::SemiAmp(P,ecc,Mint,M,cosi);
        // a0 = MassConv::SemiPhotPl(P,Mint,M,plx);
        // a0 = MassConv::SemiPhotfromK(P,K,ecc,cosi,plx);
        K = MassConv::KfromSemiPhot(P,a0,ecc,cosi,plx);
        
        A = a0*(cos(omega) * cos(Omega) - sin(omega) * sin(Omega) * cosi);
        B = a0*(cos(omega) * sin(Omega) + sin(omega) * cos(Omega) * cosi);
        F = -a0*(sin(omega) * cos(Omega) + cos(omega) * sin(Omega) * cosi);
        G = -a0*(sin(omega) * sin(Omega) - cos(omega) * cos(Omega) * cosi);
        
        auto wk = brandt::keplerian_gaia(GAIA_data.t,GAIA_data.psi, A, B, F, G, ecc, P, phi, GAIA_data.M0_epoch);
        for(size_t i=0; i<N_GAIA; i++)
            mu_GAIA[i] += wk[i];
        auto v = brandt::keplerian(RV_data.t, P, K, ecc, omega, phi, GAIA_data.M0_epoch);
        for(size_t i=0; i<N_RV; i++)
            mu_RV[i] += v[i];
            
    }

    #if TIMING
    auto end = std::chrono::high_resolution_clock::now();
    cout << "Model eval took " << std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count()*1E-6 << " ms" << std::endl;
    #endif

}

// void RVGAIAmodel::get_interior_masses()
// {
//     // Calculate and save the total mass interior to each orbit by comparing periods
//     double M, P;
//     const vector< vector<double> >& components = planets.get_components();
//     size_t NP = components.size();
//     if (known_object)
//     {
//         for (int j = 0; j < n_known_object; j++)
//         {
//             KO_Mints[j] = star_mass;
//             for (int i = 0; i < n_known_object; i++)
//             {
//                 if (KO_P[i] < KO_P[j])
//                 {
//                     KO_Mints[j] += KO_M[i];
//                 }
//             }
//             for (size_t i = 0; i < NP; i++)
//             {
//                 if (components[i][0] < KO_P[j])
//                 {
//                     KO_Mints[j] += components[i][3];
//                 }
//             }
//         }
//     }
//     for (size_t j = 0; j < NP; j++)
//     {
//         Mints[j] = star_mass;
//         if (known_object)
//         {
//             for (int i = 0; i < n_known_object; i++)
//             {
//                 if (KO_P[i] < components[j][0])
//                 {
//                     Mints[j] += KO_M[i];
//                 }
//             }
//         }
//         for (size_t i = 0; i < NP; i++)
//         {
//             if (components[i][0] < components[j][0])
//             {
//                 Mints[j] += components[i][3];
//             }
//         }
//     }

// }


void RVGAIAmodel::remove_known_object()
{
    double a0, K;
    double A, B, F, G; //, X, Y;
    for (int j = 0; j < n_known_object; j++)
    {
        // K = MassConv::SemiAmp(KO_P[j], KO_e[j], KO_Mints[j], KO_M[j], KO_cosi[j]);
        // a0 = MassConv::SemiPhotPl(KO_P[j], KO_Mints[j], KO_M[j], plx);

        // a0 = MassConv::SemiPhotfromK(KO_P[j],KO_K[j],KO_e[j],KO_cosi[j],plx);
        // K = KO_K[j];
        K = MassConv::KfromSemiPhot(KO_P[j],KO_a[j],KO_e[j],KO_cosi[j],plx);
        a0 = KO_a[j];
        
        A = a0*(cos(KO_w[j]) * cos(KO_W[j]) - sin(KO_w[j]) * sin(KO_W[j]) * KO_cosi[j]);
        B = a0*(cos(KO_w[j]) * sin(KO_W[j]) + sin(KO_w[j]) * cos(KO_W[j]) * KO_cosi[j]);
        F = -a0*(sin(KO_w[j]) * cos(KO_W[j]) + cos(KO_w[j]) * sin(KO_W[j]) * KO_cosi[j]);
        G = -a0*(sin(KO_w[j]) * sin(KO_W[j]) - cos(KO_w[j]) * cos(KO_W[j]) * KO_cosi[j]);

        if (KO_in_astrometry[j]) {
            auto wk = brandt::keplerian_gaia(GAIA_data.t, GAIA_data.psi, A, B, F, G, KO_e[j], KO_P[j], KO_phi[j], GAIA_data.M0_epoch);
            for (size_t i = 0; i < GAIA_data.N(); i++)
                mu_GAIA[i] -= wk[i];
        } 

        auto v = brandt::keplerian(RV_data.t, KO_P[j], K, KO_e[j], KO_w[j], KO_phi[j], GAIA_data.M0_epoch);
        for (size_t i = 0; i < RV_data.N(); i++)
        {
            mu_RV[i] -= v[i];
        }
    }
}


void RVGAIAmodel::add_known_object()
{
    double a0, K;
    double A, B, F, G; //, X, Y;
    for (int j = 0; j < n_known_object; j++)
    {
        // K = MassConv::SemiAmp(KO_P[j], KO_e[j], KO_Mints[j], KO_M[j], KO_cosi[j]);
        // a0 = MassConv::SemiPhotPl(KO_P[j], KO_Mints[j], KO_M[j], plx);

        // a0 = MassConv::SemiPhotfromK(KO_P[j],KO_K[j],KO_e[j],KO_cosi[j],plx);
        // K = KO_K[j];
        K = MassConv::KfromSemiPhot(KO_P[j],KO_a[j],KO_e[j],KO_cosi[j],plx);
        a0 = KO_a[j];

        A = a0*(cos(KO_w[j]) * cos(KO_W[j]) - sin(KO_w[j]) * sin(KO_W[j]) * KO_cosi[j]);
        B = a0*(cos(KO_w[j]) * sin(KO_W[j]) + sin(KO_w[j]) * cos(KO_W[j]) * KO_cosi[j]);
        F = -a0*(sin(KO_w[j]) * cos(KO_W[j]) + cos(KO_w[j]) * sin(KO_W[j]) * KO_cosi[j]);
        G = -a0*(sin(KO_w[j]) * sin(KO_W[j]) - cos(KO_w[j]) * cos(KO_W[j]) * KO_cosi[j]);
        
        if (KO_in_astrometry[j]) {
            auto wk = brandt::keplerian_gaia(GAIA_data.t, GAIA_data.psi, A, B, F, G, KO_e[j], KO_P[j], KO_phi[j], GAIA_data.M0_epoch);
            for (size_t i = 0; i < GAIA_data.N(); i++)
                mu_GAIA[i] += wk[i];
        }

        auto v = brandt::keplerian(RV_data.t, KO_P[j], K, KO_e[j], KO_w[j], KO_phi[j], GAIA_data.M0_epoch);
        for (size_t i = 0; i < RV_data.N(); i++)
        {
            mu_RV[i] += v[i];
        }
    }
}

void RVGAIAmodel::remove_transiting_planet()
{
    const double twopi = 2.0 * M_PI;
    double K;
    for (int j = 0; j < n_transiting_planet; j++) {
        double w = TR_w[j], e = TR_e[j], P = TR_P[j], Tc = TR_Tc[j];

        double A = TR_a[j]*(cos(TR_w[j]) * cos(TR_W[j]) - sin(TR_w[j]) * sin(TR_W[j]) * TR_cosi[j]);
        double B = TR_a[j]*(cos(TR_w[j]) * sin(TR_W[j]) + sin(TR_w[j]) * cos(TR_W[j]) * TR_cosi[j]);
        double F = -TR_a[j]*(sin(TR_w[j]) * cos(TR_W[j]) + cos(TR_w[j]) * sin(TR_W[j]) * TR_cosi[j]);
        double G = -TR_a[j]*(sin(TR_w[j]) * sin(TR_W[j]) - cos(TR_w[j]) * cos(TR_W[j]) * TR_cosi[j]);
        
        // Tc -> phi
        double f_c = M_PI / 2.0 - w;
        double E_c = 2.0 * atan2(sqrt(1.0 - e) * sin(f_c/2.0),
                                 sqrt(1.0 + e) * cos(f_c/2.0));
        double M_c = E_c - e * sin(E_c);
        double phi = M_c + twopi * (GAIA_data.M0_epoch - Tc) / P;
        phi = fmod(phi, twopi);
        if (phi < 0) phi += twopi;

        K = MassConv::KfromSemiPhot(P,TR_a[j],e,TR_cosi[j],plx);

        auto wk = brandt::keplerian_gaia(GAIA_data.t, GAIA_data.psi, A, B, F, G, e, P, phi, GAIA_data.M0_epoch);
        for (size_t i = 0; i < GAIA_data.N(); i++)
            mu_GAIA[i] -= wk[i];

        auto v = brandt::keplerian(RV_data.t, P, K, e, w, phi, GAIA_data.M0_epoch);
        for (size_t i = 0; i < RV_data.N(); i++)
            mu_RV[i] -= v[i];
    }
}

void RVGAIAmodel::add_transiting_planet()
{
    const double twopi = 2.0 * M_PI;
    double K;
    for (int j = 0; j < n_transiting_planet; j++) {
        double w = TR_w[j], e = TR_e[j], P = TR_P[j], Tc = TR_Tc[j];

        double A = TR_a[j]*(cos(TR_w[j]) * cos(TR_W[j]) - sin(TR_w[j]) * sin(TR_W[j]) * TR_cosi[j]);
        double B = TR_a[j]*(cos(TR_w[j]) * sin(TR_W[j]) + sin(TR_w[j]) * cos(TR_W[j]) * TR_cosi[j]);
        double F = -TR_a[j]*(sin(TR_w[j]) * cos(TR_W[j]) + cos(TR_w[j]) * sin(TR_W[j]) * TR_cosi[j]);
        double G = -TR_a[j]*(sin(TR_w[j]) * sin(TR_W[j]) - cos(TR_w[j]) * cos(TR_W[j]) * TR_cosi[j]);
        
        // Tc -> phi
        double f_c = M_PI / 2.0 - w;
        double E_c = 2.0 * atan2(sqrt(1.0 - e) * sin(f_c/2.0),
                                 sqrt(1.0 + e) * cos(f_c/2.0));
        double M_c = E_c - e * sin(E_c);
        double phi = M_c + twopi * (GAIA_data.M0_epoch - Tc) / P;
        phi = fmod(phi, twopi);
        if (phi < 0) phi += twopi;

        K = MassConv::KfromSemiPhot(P,TR_a[j],e,TR_cosi[j],plx);

        auto wk = brandt::keplerian_gaia(GAIA_data.t, GAIA_data.psi, A, B, F, G, e, P, phi, GAIA_data.M0_epoch);
        for (size_t i = 0; i < GAIA_data.N(); i++)
            mu_GAIA[i] += wk[i];

        auto v = brandt::keplerian(RV_data.t, P, K, e, w, phi, GAIA_data.M0_epoch);
        for (size_t i = 0; i < RV_data.N(); i++)
            mu_RV[i] += v[i];
    }
}

double RVGAIAmodel::perturb(RNG& rng)
{
    #if TIMING
    auto begin = std::chrono::high_resolution_clock::now();  // start timing
    #endif
    

    double logH = 0.;
    auto actind = RV_data.get_actind();
    double tmid = RV_data.get_t_middle();

    if(rng.rand() <= 0.7) // perturb planet parameters and star mass
    {
        logH += planets.perturb(rng, false);
        // planets.consolidate_diff();

        // star_mass_prior->perturb(star_mass,rng);

        // get_interior_masses();

        calculate_mu();
    }
    else if(rng.rand() <= 0.4) // perturb jitter(s) + known_object
    {
        
        logH += J_GAIA_prior->perturb(jitter_GAIA, rng);
        if(RV_data._multi)
        {
            for(int i=0; i<jitters.size(); i++)
                logH += J_RV_prior->perturb(jitters[i], rng);
        }
        else
        {
            logH += J_RV_prior->perturb(jitter_RV, rng);
        }
        
        if (studentt)
        {
            logH += nu_GAIA_prior->perturb(nu_GAIA, rng);
            logH += nu_RV_prior->perturb(nu_RV, rng);
        }


        if (known_object)
        {
            remove_known_object();

            for (int i=0; i<n_known_object; i++){
                logH += KO_Pprior[i]->perturb(KO_P[i], rng);
                logH += KO_aprior[i]->perturb(KO_a[i], rng);
                logH += KO_eprior[i]->perturb(KO_e[i], rng);
                logH += KO_phiprior[i]->perturb(KO_phi[i], rng);
                logH += KO_wprior[i]->perturb(KO_w[i], rng);
                logH += KO_cosiprior[i]->perturb(KO_cosi[i], rng);
                logH += KO_Wprior[i]->perturb(KO_W[i], rng);
            }

            // get_interior_masses();

            add_known_object();

        }

        if (transiting_planet)
        {
            remove_transiting_planet();

            for (int i = 0; i < n_transiting_planet; i++)
            {
                logH += TR_Pprior[i]->perturb(TR_P[i], rng);
                logH += TR_aprior[i]->perturb(TR_a[i], rng);
                logH += TR_eprior[i]->perturb(TR_e[i], rng);
                logH += TR_Tcprior[i]->perturb(TR_Tc[i], rng);
                logH += TR_wprior[i]->perturb(TR_w[i], rng);
                logH += TR_cosiprior[i]->perturb(TR_cosi[i], rng);
                logH += TR_Wprior[i]->perturb(TR_W[i], rng);
            }

            add_transiting_planet();
        }

        if (scan_dep_signal) {
            for (int j=0; j<n_scan_dep_components; j++){
                for(size_t i=0; i<mu_GAIA.size(); i++){
                    mu_GAIA[i] -= Ak[j] * cos((j*2 + 3)*(GAIA_data.psi[i] - thetak[j]));
                }
                logH += Ak_prior[j]->perturb(Ak[j], rng);
                logH += thetak_prior[j]->perturb(thetak[j], rng);
                for(size_t i=0; i<mu_GAIA.size(); i++){
                    mu_GAIA[i] += Ak[j] * cos((j*2 + 3)*(GAIA_data.psi[i] - thetak[j]));
                }
            }
        }
        
    }
    else //perturb background solution
    {
        //subtract astrometric solution
        for(size_t i=0; i<mu_GAIA.size(); i++)
        {
            mu_GAIA[i] += -(da + mua * daytoyear * (GAIA_data.t[i]-GAIA_data.M0_epoch)) * sin(GAIA_data.psi[i]) - (dd + mud * daytoyear * (GAIA_data.t[i]-GAIA_data.M0_epoch)) * cos(GAIA_data.psi[i]) - plx*GAIA_data.pf[i];
            if (acceleration){
                mu_GAIA[i] += - (accela * daytoyear2 * pow((GAIA_data.t[i]-GAIA_data.M0_epoch),2) / 2) * sin(GAIA_data.psi[i]) - (acceld * daytoyear2 * pow((GAIA_data.t[i]-GAIA_data.M0_epoch),2) / 2) * cos(GAIA_data.psi[i]);
                if (jerk){
                    mu_GAIA[i] += - (jerka * daytoyear3 * pow((GAIA_data.t[i]-GAIA_data.M0_epoch),3) / 6) * sin(GAIA_data.psi[i]) - (jerkd * daytoyear3 * pow((GAIA_data.t[i]-GAIA_data.M0_epoch),3) / 6) * cos(GAIA_data.psi[i]);
                }
            }
        }

        // propose new parameters
        if (!marginalise_baseline) {
            logH += da_prior->perturb(da, rng);
            logH += dd_prior->perturb(dd, rng);
            logH += mua_prior->perturb(mua, rng);
            logH += mud_prior->perturb(mud, rng);
            if (acceleration){
                logH += accela_prior->perturb(accela, rng);
                logH += acceld_prior->perturb(acceld, rng);
                if (jerk){
                    jerka_prior->perturb(jerka, rng);
                    jerkd_prior->perturb(jerkd, rng);
                }
            }
        }
        plx_prior->perturb(plx, rng);

        //add astrometric solution back in
        for(size_t i=0; i<mu_GAIA.size(); i++)
        {
            mu_GAIA[i] += (da + mua * daytoyear * (GAIA_data.t[i]-GAIA_data.M0_epoch)) * sin(GAIA_data.psi[i]) + (dd + mud * daytoyear * (GAIA_data.t[i]-GAIA_data.M0_epoch)) * cos(GAIA_data.psi[i]) + plx*GAIA_data.pf[i];
            if (acceleration){
                mu_GAIA[i] += (accela * daytoyear2 * pow((GAIA_data.t[i]-GAIA_data.M0_epoch),2) / 2) * sin(GAIA_data.psi[i]) + (acceld * daytoyear2 * pow((GAIA_data.t[i]-GAIA_data.M0_epoch),2) / 2) * cos(GAIA_data.psi[i]);
                if (jerk){
                    mu_GAIA[i] += (jerka * daytoyear3 * pow((GAIA_data.t[i]-GAIA_data.M0_epoch),3) / 6) * sin(GAIA_data.psi[i]) + (jerkd * daytoyear3 * pow((GAIA_data.t[i]-GAIA_data.M0_epoch),3) / 6) * cos(GAIA_data.psi[i]);
                }
            }
        }
        
        for(size_t i=0; i<mu_RV.size(); i++)
        {
            //subtract vsys
            mu_RV[i] -= background;
            if(trend) {
                mu_RV[i] -= slope * (RV_data.t[i] - tmid) +
                            quadr * pow(RV_data.t[i] - tmid, 2) +
                            cubic * pow(RV_data.t[i] - tmid, 3);
            }
            if(RV_data._multi) {
                for(size_t j=0; j<offsets.size(); j++){
                    if (RV_data.obsi[i] == j+1) { mu_RV[i] -= offsets[j]; }
                }
            }
    
            if(indicator_correlations) {
                for(size_t j = 0; j < RV_data.number_indicators; j++){
                    mu_RV[i] -= betas[j] * actind[j][i];
                }
            }
        }
        logH += plx_prior->perturb(plx, rng);
        
        // propose new vsys
        if (!marginalise_C)
            logH += Cprior->perturb(background, rng);

        // propose new instrument offsets
        if (RV_data._multi){
            for(unsigned j=0; j<offsets.size(); j++){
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
            for(size_t j = 0; j < RV_data.number_indicators; j++){
                logH += betaprior->perturb(betas[j], rng);
            }
        }
        
        for(size_t i=0; i<mu_RV.size(); i++)
        {
            mu_RV[i] += background;
            if(trend) {
                mu_RV[i] += slope * (RV_data.t[i] - tmid) +
                            quadr * pow(RV_data.t[i] - tmid, 2) +
                            cubic * pow(RV_data.t[i] - tmid, 3);
            }
            if(RV_data._multi) {
                for(size_t j=0; j<offsets.size(); j++){
                    if (RV_data.obsi[i] == j+1) { mu_RV[i] += offsets[j]; }
                }
            }

            if(indicator_correlations) {
                for(size_t j = 0; j < RV_data.number_indicators; j++){
                    mu_RV[i] += betas[j]*actind[j][i];
                }
            }
        }
        
    }


    #if TIMING
    auto end = std::chrono::high_resolution_clock::now();
    cout << "Perturb took ";
    cout << std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count()*1E-6;
    cout << " ms" << std::endl;
    #endif

    return logH;
}


double RVGAIAmodel::marginalised_log_likelihood_GAIA() const
{
    const size_t N = GAIA_data.N();
    const auto& w = GAIA_data.get_w();
    const auto& wsig = GAIA_data.get_wsig();

    const auto priors = baseline_priors();
    const size_t p = priors.size();

    Eigen::VectorXd m(p), lam_inv(p);
    double logdetLambda = 0.0;
    for (size_t k = 0; k < p; k++)
    {
        auto [mean, sigma, _1, _2] = priors[k]->getpars();
        m(k) = mean;
        lam_inv(k) = 1.0 / (sigma * sigma);
        logdetLambda += 2.0 * std::log(sigma);
    }

    Eigen::MatrixXd XtDX = Eigen::MatrixXd::Zero(p, p);
    Eigen::VectorXd XtDr = Eigen::VectorXd::Zero(p);
    Eigen::VectorXd x(p);
    double chi0 = 0.0, logdetD = 0.0;
    const double jit2 = jitter_GAIA * jitter_GAIA;

    for (size_t i = 0; i < N; i++)
    {
        const double var = wsig[i] * wsig[i] + jit2;
        const double invvar = 1.0 / var;

        baseline_design_row(i, x.data());

        // mu_GAIA already contains planets, KO, TR, scan-dependent signal and plx*pf
        const double r0 = w[i] - mu_GAIA[i] - x.dot(m);

        XtDX.selfadjointView<Eigen::Lower>().rankUpdate(x, invvar);
        XtDr += (invvar * r0) * x;
        chi0 += r0 * r0 * invvar;
        logdetD += std::log(var);
    }

    Eigen::MatrixXd A = XtDX.selfadjointView<Eigen::Lower>();
    A.diagonal() += lam_inv;

    Eigen::LLT<Eigen::MatrixXd> llt(A);
    if (llt.info() != Eigen::Success)
        return -std::numeric_limits<double>::infinity();

    const double logdetA = 2.0 * llt.matrixLLT().diagonal().array().log().sum();
    const double qAinvq = XtDr.dot(llt.solve(XtDr));

    return -0.5 * (N * std::log(2.0 * M_PI) + logdetD + logdetLambda
                   + logdetA + chi0 - qAinvq);
}

double RVGAIAmodel::marginalised_log_likelihood_RV() const
{
    const size_t N = RV_data.N();
    const auto& y = RV_data.get_y();
    const auto& sig = RV_data.get_sig();
    const auto& obsi = RV_data.get_obsi();

    const auto [Cmean, Csigma, _1, _2] = Cprior->getpars();

    double chi0 = 0.0, logdetD = 0.0, S0 = 0.0, S1 = 0.0;
    for (size_t i = 0; i < N; ++i)
    {
        double jit = RV_data._multi ? jitters[obsi[i] - 1] : jitter_RV;
        double var = sig[i] * sig[i] + jit * jit;
        double invvar = 1.0 / var;

        // mu_RV contains planets, KO, TR, trend, offsets, betas (background = 0)
        double resid = y[i] - mu_RV[i] - Cmean;

        chi0 += resid * resid * invvar;
        logdetD += std::log(var);
        S0 += invvar;
        S1 += resid * invvar;
    }

    double A = 1.0 / (Csigma * Csigma) + S0;

    return -0.5 * (N * std::log(2.0 * M_PI) + logdetD + 2.0 * std::log(Csigma)
                   + std::log(A) + chi0 - S1 * S1 / A);
}


/**
 * Calculate the log-likelihood for the current values of the parameters.
 * 
 * @return double the log-likelihood
*/
double RVGAIAmodel::log_likelihood() const
{
    size_t N_GAIA = GAIA_data.N();
    size_t N_RV = RV_data.N();
    
    const auto& w = GAIA_data.get_w();
    const auto& wsig = GAIA_data.get_wsig();
    
    const auto& y = RV_data.get_y();
    const auto& sig = RV_data.get_sig();
    const auto& obsi = RV_data.get_obsi();

    double logL = 0.;


    #if TIMING
    auto begin = std::chrono::high_resolution_clock::now();  // start timing
    #endif
    
    double jit_GAIA = jitter_GAIA;

    if (studentt){
        // The following code calculates the log likelihood 
        // in the case of a t-Student model
        double var, jit, var_GAIA;
        double c_nu_GAIA = std::lgamma(0.5*(nu_GAIA + 1.)) - std::lgamma(0.5*nu_GAIA) - 0.5*log(M_PI*nu_GAIA);
        for(size_t i=0; i<N_GAIA; i++)
        {
            var_GAIA = wsig[i]*wsig[i] +jit_GAIA*jit_GAIA;

            logL += c_nu_GAIA - 0.5*log(var_GAIA) - 0.5*(nu_GAIA + 1.)*log(1. + pow(w[i] - mu_GAIA[i], 2)/var_GAIA/nu_GAIA);
        }
        
        double c_nu_RV = std::lgamma(0.5*(nu_RV + 1.)) - std::lgamma(0.5*nu_RV) - 0.5*log(M_PI*nu_RV);
        for(size_t i=0; i<N_RV; i++)
        {
            if(RV_data._multi)
            {
                jit = jitters[obsi[i]-1];
                var = sig[i]*sig[i] + jit*jit;
            }
            else
                var = sig[i]*sig[i] + jitter_RV*jitter_RV;

            logL += c_nu_RV - 0.5*log(var) - 0.5*(nu_RV + 1.)*log(1. + pow(y[i] - mu_RV[i], 2)/var/nu_RV);
        }

    }

    else{
        // Gaussian likelihood
        if (marginalise_baseline) {
            logL += marginalised_log_likelihood_GAIA();
        }
        else {
            double var_GAIA;
            for (size_t i = 0; i < N_GAIA; i++)
            {
                var_GAIA = wsig[i]*wsig[i] + jit_GAIA*jit_GAIA;
                logL += - halflog2pi - 0.5*log(var_GAIA)
                        - 0.5*(pow(w[i] - mu_GAIA[i], 2)/var_GAIA);
            }
        }
        
        if (marginalise_C) {
            logL += marginalised_log_likelihood_RV();
        }
        else {
            double var, jit;
            for (size_t i = 0; i < N_RV; i++)
            {
                if (RV_data._multi) {
                    jit = jitters[obsi[i]-1];
                    var = sig[i]*sig[i] + jit*jit;
                }
                else
                    var = sig[i]*sig[i] + jitter_RV*jitter_RV;

                logL += - halflog2pi - 0.5*log(var)
                        - 0.5*(pow(y[i] - mu_RV[i], 2)/var);
            }
        }
    }
    
    #if TIMING
    auto end = std::chrono::high_resolution_clock::now();
    cout << "Likelihood took " << std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count()*1E-6 << " ms" << std::endl;
    #endif

    if(std::isnan(logL) || std::isinf(logL))
    {
        logL = -std::numeric_limits<double>::infinity();
    }
    return logL;
}

double RVGAIAmodel::get_log_likelihood(std::vector<double> parameters)
{
    setPriors();

    size_t k = 0;

    jitter_GAIA = parameters[k++];

    if (RV_data._multi)
    {
        for (int j = 0; j < jitters.size(); j++)
            jitters[j] = parameters[k++];
    }
    else
        jitter_RV = parameters[k++];

    if(trend)
    {
        if (degree >= 1) slope = parameters[k++];
        if (degree >= 2) quadr = parameters[k++];
        if (degree == 3) cubic = parameters[k++];
    }
    
    if (RV_data._multi){
        for (size_t j = 0; j < offsets.size(); j++)
        {
            offsets[j] = parameters[k++];
        }
    }

    if(indicator_correlations){
        for (int j = 0; j < RV_data.number_indicators; j++)
        {
            betas[j] = parameters[k++];
        }
    }


    da = parameters[k++];
    dd = parameters[k++];
    mua = parameters[k++];
    mud = parameters[k++];
    plx = parameters[k++];

    if (acceleration){
        accela = parameters[k++];
        acceld = parameters[k++];
        if (jerk){
            jerka = parameters[k++];
            jerkd = parameters[k++];
        }
    }

    if (scan_dep_signal){
        for (auto &A: Ak)          A = parameters[k++];
        for (auto &theta: thetak)  theta = parameters[k++];
    }

    if(known_object){ // KO mode!
        remove_known_object();
        for (auto &P: KO_P)        P = parameters[k++];
        for (auto &phi: KO_phi)    phi = parameters[k++];
        for (auto &e: KO_e)        e = parameters[k++];
        for (auto &a: KO_a)        a = parameters[k++];
        for (auto &w: KO_w)        w = parameters[k++];
        for (auto &cosi: KO_cosi)  cosi = parameters[k++];
        for (auto &Om: KO_W)       Om = parameters[k++];
        add_known_object();
    }

    if(transiting_planet){
        remove_transiting_planet();
        for (auto &P: TR_P)        P = parameters[k++];
        for (auto &a: TR_a)        a = parameters[k++];
        for (auto &Tc: TR_Tc)      Tc = parameters[k++];
        for (auto &e: TR_e)        e = parameters[k++];
        for (auto &w: TR_w)        w = parameters[k++];
        for (auto &cosi: TR_cosi)  cosi = parameters[k++];
        for (auto &Om: TR_W)       Om = parameters[k++];
        add_transiting_planet();
    }

    k++; // n_dimensions
    const size_t n_dimensions = 7;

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

    if (studentt) {
        nu_GAIA = parameters[k++];
        nu_RV = parameters[k++];
    }

    background = parameters[k++];

    if (marginalise_baseline) {
        da = dd = mua = mud = 0.0;
        accela = acceld = jerka = jerkd = 0.0;
    }
    if (marginalise_C)
        background = 0.0;


    calculate_mu();
    // calculate_mu_bkg();

    return log_likelihood();

}


std::tuple<std::vector<double>, std::vector<std::vector<double>>>
RVGAIAmodel::get_conditional_marginalised(std::vector<double> parameters)
{
    // sets the whole state and recomputes mu_RV, mu_GAIA *without* the marginalised parameters
    get_log_likelihood(parameters);

    const size_t pb = marginalise_baseline ? baseline_priors().size() : 0;
    const size_t q = (marginalise_C ? 1 : 0) + pb;

    std::vector<double> mean(q, 0.0);
    std::vector<std::vector<double>> cov(q, std::vector<double>(q, 0.0));
    size_t off = 0;

    auto store = [&](const std::pair<Eigen::VectorXd, Eigen::MatrixXd>& post) {
        const size_t p = post.first.size();
        for (size_t i = 0; i < p; i++) {
            mean[off + i] = post.first(i);
            for (size_t j = 0; j < p; j++)
                cov[off + i][off + j] = post.second(i, j);
        }
        off += p;
    };

    if (marginalise_C)
    {
        const size_t N = RV_data.N();
        const auto& y = RV_data.get_y();
        const auto& sig = RV_data.get_sig();
        const auto& obsi = RV_data.get_obsi();

        Eigen::MatrixXd X = Eigen::MatrixXd::Ones(N, 1);
        Eigen::VectorXd r(N), ivar(N);
        for (size_t i = 0; i < N; i++) {
            double jit = RV_data._multi ? jitters[obsi[i] - 1] : jitter_RV;
            ivar(i) = 1.0 / (sig[i] * sig[i] + jit * jit);
            r(i) = y[i] - mu_RV[i];
        }
        const auto [cm, cs, _1, _2] = Cprior->getpars();
        store(conditional_gaussian(X, r, ivar,
                                   Eigen::VectorXd::Constant(1, cm),
                                   Eigen::VectorXd::Constant(1, cs)));
    }

    if (marginalise_baseline)
    {
        const size_t N = GAIA_data.N();
        const auto& w = GAIA_data.get_w();
        const auto& wsig = GAIA_data.get_wsig();
        const auto priors = baseline_priors();

        Eigen::MatrixXd X(N, pb);
        Eigen::VectorXd r(N), ivar(N), m(pb), s(pb);
        for (size_t i = 0; i < N; i++) {
            ivar(i) = 1.0 / (wsig[i] * wsig[i] + jitter_GAIA * jitter_GAIA);
            r(i) = w[i] - mu_GAIA[i];
            Eigen::VectorXd row(pb);
            baseline_design_row(i, row.data());
            X.row(i) = row.transpose();
        }
        for (size_t k = 0; k < pb; k++) {
            const auto [mean_k, sigma_k, _1, _2] = priors[k]->getpars();
            m(k) = mean_k;
            s(k) = sigma_k;
        }
        store(conditional_gaussian(X, r, ivar, m, s));
    }

    return {mean, cov};
}


void RVGAIAmodel::print(std::ostream& out) const
{
    // output precision
    out.setf(ios::fixed,ios::floatfield);
    out.precision(8);

    out<<jitter_GAIA<<'\t';
    
    if (RV_data._multi)
    {
        for(int j=0; j<jitters.size(); j++)
            out<<jitters[j]<<'\t';
    }
    else
        out<<jitter_RV<<'\t';

    if(trend)
    {
        out.precision(15);
        if (degree >= 1) out << slope << '\t';
        if (degree >= 2) out << quadr << '\t';
        if (degree == 3) out << cubic << '\t';
        out.precision(8);
    }
        
    if (RV_data._multi){
        for(int j=0; j<offsets.size(); j++){
            out<<offsets[j]<<'\t';
        }
    }

    if(indicator_correlations){
        for(int j=0; j<RV_data.number_indicators; j++){
            out<<betas[j]<<'\t';
        }
    }

    out.precision(24);

    // out << star_mass << '\t';
    
    out << da << '\t';
    out << dd << '\t';
    out << mua << '\t';
    out << mud << '\t';
    out << plx << '\t';

    if (acceleration){
        out << accela << '\t';
        out << acceld << '\t';
        if (jerk){
            out << jerka << '\t';
            out << jerkd << '\t';
        }
    }
    
    out.precision(8);

    //auto data = get_data();
    if (scan_dep_signal){
        for (auto A: Ak) out << A << "\t";
        for (auto theta: thetak) out << theta << "\t";
    }

    if(known_object){ // KO mode!
        for (auto P: KO_P) out << P << "\t";
        for (auto phi: KO_phi) out << phi << "\t";
        for (auto e: KO_e) out << e << "\t";
        for (auto a: KO_a) out << a << "\t";
        for (auto w: KO_w) out << w << "\t";
        for (auto cosi: KO_cosi) out << cosi << "\t";
        for (auto Om: KO_W) out << Om << "\t";
    }

    if(transiting_planet){
        for (auto P: TR_P)   out << P  << "\t";
        for (auto a: TR_a)   out << a  << "\t";
        for (auto Tc: TR_Tc) out << Tc << "\t";
        for (auto e: TR_e)   out << e  << "\t";
        for (auto w: TR_w)   out << w  << "\t";
        for (auto cosi: TR_cosi) out << cosi << "\t";
        for (auto Om: TR_W) out << Om << "\t";
    }

    planets.print(out);

    out << ' ' << staleness << ' ';

    if (studentt)
    {
        out << '\t' << nu_GAIA << '\t';
        out << '\t' << nu_RV << '\t';
    }
        
    out << background;

}


string RVGAIAmodel::description() const
{
    string desc;
    string sep = "   ";

    desc += "jitter_GAIA"+sep;
    
    if (RV_data._multi)
    {
        for(int j=0; j<jitters.size(); j++)
           desc += "jitter_RV" + std::to_string(j+1) + sep;
    }
    else
        desc += "jitter_RV" + sep;

    if(trend)
    {
        if (degree >= 1) desc += "slope" + sep;
        if (degree >= 2) desc += "quadr" + sep;
        if (degree == 3) desc += "cubic" + sep;
    }


    if (RV_data._multi){
        for(unsigned j=0; j<offsets.size(); j++)
            desc += "offset" + std::to_string(j+1) + sep;
    }

    if(indicator_correlations){
        for(int j=0; j<RV_data.number_indicators; j++){
            desc += "beta" + std::to_string(j+1) + sep;
        }
    }

    // desc += "star_mass" + sep;

    desc += "da" + sep;
    desc += "dd" + sep;
    desc += "mua" + sep;
    desc += "mud" + sep;
    desc += "parallax" + sep;

    if (acceleration){
        desc += "accela" + sep;
        desc += "acceld" + sep;
        if (jerk){
            desc += "jerka" + sep;
            desc += "jerkd" + sep;
        }
    }

    //auto data = get_data();
    if (scan_dep_signal){
        for (int i=0; i<n_scan_dep_components; i++)
            desc += "Amp"+std::to_string(i*2 + 3) + sep;
        for (int i=0; i<n_scan_dep_components; i++)
            desc += "theta"+std::to_string(i*2 + 3) + sep;
    }

    auto printi = [&](const size_t n, const string& name )
    {
        for(size_t i = 0; i < n; i++) 
        {
            desc += name + std::to_string(i + index_from) + sep;
        }
    };

    if(known_object) { // KO mode!
        printi(n_known_object, "KO_P");
        printi(n_known_object, "KO_phi");
        printi(n_known_object, "KO_ecc");
        printi(n_known_object, "KO_a");
        printi(n_known_object, "KO_w");
        printi(n_known_object, "KO_cosi");
        printi(n_known_object, "KO_W");
    }
    
    if(transiting_planet) {
        printi(n_transiting_planet, "TR_P");
        printi(n_transiting_planet, "TR_a");
        printi(n_transiting_planet, "TR_Tc");
        printi(n_transiting_planet, "TR_ecc");
        printi(n_transiting_planet, "TR_w");
        printi(n_transiting_planet, "TR_cosi");
        printi(n_transiting_planet, "TR_W");
    }

    desc += "ndim" + sep + "maxNp" + sep;

    desc += "Np" + sep;

    int maxpl = planets.get_max_num_components();
    if (maxpl > 0) {
        printi(maxpl, "P");
        printi(maxpl, "phi");
        printi(maxpl, "ecc");
        printi(maxpl, "a");
        printi(maxpl, "w");
        printi(maxpl, "cosi");
        printi(maxpl, "W");
    }

    desc += "staleness" + sep;
    if (studentt)
    {
        desc += "nu_GAIA" + sep;
        desc += "nu_RV" + sep;
    }
        
    desc += "vsys";
    
    return desc;
}

/**
 * Save the options of the current model in a INI file.
 * 
*/
void RVGAIAmodel::save_setup() {
    std::fstream fout("kima_model_setup.txt", std::ios::out);
    fout << std::boolalpha << std::fixed;
    fout.precision(15);

    fout << "; " << timestamp() << endl << endl;

    fout << "[kima]" << endl;

    fout << "model: " << "RVGAIAmodel" << endl << endl;
    fout << "fix: " << fix << endl;
    fout << "npmax: " << npmax << endl << endl;
    
    fout << "trend: " << trend << endl;
    fout << "degree: " << degree << endl;
    fout << "multi_instrument: " << RV_data._multi << endl;
    fout << "known_object: " << known_object << endl;
    fout << "n_known_object: " << n_known_object << endl;
    fout << "transiting_planet: " << transiting_planet << endl;
    fout << "n_transiting_planet: " << n_transiting_planet << endl;
    fout << "marginalise_baseline: " << marginalise_baseline << endl;
    fout << "marginalise_C: " << marginalise_C << endl;

    fout << "studentt: " << studentt << endl;
    fout << endl;

    fout << endl;

    fout << "[GAIAdata]" << endl;
    fout << "file: " << GAIA_data._datafile << endl;
    fout << "units: " << GAIA_data._units << endl;
    fout << "skip: " << GAIA_data._skip << endl;
    
    fout << "[RVdata]" << endl;
    fout << "file: " << RV_data._datafile << endl;
    fout << "units: " << RV_data._units << endl;
    fout << "skip: " << RV_data._skip << endl;
    fout << "multi: " << RV_data._multi << endl;

    fout << "files: ";
    for (auto f: RV_data._datafiles)
        fout << f << ",";
    fout << endl;

    fout << "M0_epoch: " << GAIA_data.M0_epoch << endl;

    fout << endl;

    fout << "[priors.general]" << endl;
    fout << "Cprior: " << *Cprior << endl;
    fout << "J_GAIA_prior: " << *J_GAIA_prior << endl;
    fout << "J_RV_prior: " << *J_RV_prior << endl;
    
    if (trend){
        if (degree >= 1) fout << "slope_prior: " << *slope_prior << endl;
        if (degree >= 2) fout << "quadr_prior: " << *quadr_prior << endl;
        if (degree == 3) fout << "cubic_prior: " << *cubic_prior << endl;
    }

    if (RV_data._multi) {
        fout << "offsets_prior: " << *offsets_prior << endl;
        int i = 0;
        for (auto &p : individual_offset_prior) {
            fout << "individual_offset_prior[" << i << "]: " << *p << endl;
            i++;
        }
    }

    // fout << "star_mass_prior: " << *star_mass_prior <<endl;

    fout << "da_prior: " << *da_prior << endl;
    fout << "dd_prior: " << *dd_prior << endl;
    fout << "mua_prior: " << *mua_prior << endl;
    fout << "mud_prior: " << *mud_prior << endl;
    fout << "parallax_prior: " << *plx_prior << endl;

    if (acceleration){
        fout << "accela_prior: " << *accela_prior << endl;
        fout << "acceld_prior: " << *acceld_prior << endl;
        if (jerk){
            fout << "jerka _prior: " << *jerka_prior << endl;
            fout << "jerkd _prior: " << *jerkd_prior << endl;
        }
    }

    if (studentt)
    {
        fout << "nu_GAIA_prior: " << *nu_GAIA_prior << endl;
        fout << "nu_RV_prior: " << *nu_RV_prior << endl;
    }

    if (planets.get_max_num_components()>0){
        auto conditional = planets.get_conditional_prior();

        fout << endl << "[priors.planets]" << endl;
        fout << "Pprior: " << *conditional->Pprior << endl;
        fout << "phiprior: " << *conditional->phiprior << endl;
        fout << "eprior: " << *conditional->eprior << endl;
        fout << "aprior: " << *conditional->aprior << endl;
        fout << "wprior: " << *conditional->wprior << endl;
        fout << "cosiprior: " << *conditional->cosiprior << endl;
        fout << "Wprior: " << *conditional->Wprior << endl;
    }

    if (scan_dep_signal){
        fout << endl << "[priors.scan_dep_signal]" << endl;
        for(int i=0; i<n_scan_dep_components; i++){
            fout << "Ak_prior_" << i << ": " << *Ak_prior[i] << endl;
            fout << "thetak_prior_" << i << ": " << *thetak_prior[i] << endl;
        }
    }

    if (known_object) {
        fout << endl << "[priors.known_object]" << endl;
        for(int i=0; i<n_known_object; i++){
            fout << "Pprior_" << i << ": " << *KO_Pprior[i] << endl;
            fout << "aprior_" << i << ": " << *KO_aprior[i] << endl;
            fout << "eprior_" << i << ": " << *KO_eprior[i] << endl;
            fout << "phiprior_" << i << ": " << *KO_phiprior[i] << endl;
            fout << "wprior_" << i << ": " << *KO_wprior[i] << endl;
            fout << "cosiprior_" << i << ": " << *KO_cosiprior[i] << endl;
            fout << "Wprior_" << i << ": " << *KO_Wprior[i] << endl;
        }
    }

    if (transiting_planet) {
        fout << endl << "[priors.transiting_planet]" << endl;
        for (int i = 0; i < n_transiting_planet; i++)
        {
            fout << "Pprior_" << i << ": " << *TR_Pprior[i] << endl;
            fout << "aprior_" << i << ": " << *TR_aprior[i] << endl;
            fout << "eprior_" << i << ": " << *TR_eprior[i] << endl;
            fout << "Tcprior_" << i << ": " << *TR_Tcprior[i] << endl;
            fout << "wprior_" << i << ": " << *TR_wprior[i] << endl;
            fout << "cosiprior_" << i << ": " << *TR_cosiprior[i] << endl;
            fout << "Wprior_" << i << ": " << *TR_Wprior[i] << endl;
        }
    }

    fout << endl;
    fout.close();
}

using distribution = std::shared_ptr<DNest4::ContinuousDistribution>;

auto RVGAIAMODEL_DOC = R"D(
Combined analysis of Gaia epoch astrometry and radial velocity timeseries. 
Implements a sum-of-Keplerians model where the number of Keplerians can be free.
This model assumes white, uncorrelated noise. Both the central star and 
potential planets are to be given Mass priors in Solar-Mass.

Args:
    fix (bool, default=True):
        whether the number of Keplerians should be fixed
    npmax (int, default=0):
        maximum number of Keplerians
    RVdata (RVdata):
        the radial velocity data
    GAIAdata (GAIAdata):
        the astrometric data
)D";

class RVGAIAmodel_publicist : public RVGAIAmodel
{
    public:
        using RVGAIAmodel::studentt;
        using RVGAIAmodel::index_from;
        // using RVGAIAmodel::known_object;
        // using RVGAIAmodel::n_known_object;
        using RVGAIAmodel::star_mass;
        using RVGAIAmodel::RA;
        using RVGAIAmodel::DEC;
        using RVGAIAmodel::trend;
        using RVGAIAmodel::degree;
        using RVGAIAmodel::indicator_correlations;
        using RVGAIAmodel::marginalise_baseline;
        using RVGAIAmodel::marginalise_C;
        using RVGAIAmodel::KO_in_astrometry;
};


NB_MODULE(RVGAIAmodel, m) {
    // bind ConditionalPrior so it can be returned
    bind_RVGAIAConditionalPrior(m);

    nb::class_<RVGAIAmodel>(m, "RVGAIAmodel")
        .def(nb::init<bool&, int&, RVdata&, GAIAdata&>(), 
             "fix"_a, "npmax"_a, "RVdata"_a, "GAIAdata"_a, RVGAIAMODEL_DOC)
        .def("__init__", 
             [](RVGAIAmodel* self, bool fix, int npmax, GAIAdata& GAIA_data, RVdata& RV_data)
             {
                new (self) RVGAIAmodel(fix, npmax, RV_data, GAIA_data);
             },
             "fix"_a, "npmax"_a, "GAIA_data"_a, "RV_data"_a, RVGAIAMODEL_DOC)
        //
        .def("get_log_likelihood", &RVGAIAmodel::get_log_likelihood)
        // 
        .def_rw("directory", &RVGAIAmodel::directory, "directory where the model ran")
        // 
        .def_rw("fix", &RVGAIAmodel::fix, "whether the number of Keplerians is fixed")
        .def_rw("npmax", &RVGAIAmodel::npmax, "maximum number of Keplerians")
        .def_ro("RVdata", &RVGAIAmodel::RV_data, "RV dataset")
        .def_ro("GAIAdata", &RVGAIAmodel::GAIA_data, "Gaia epoch astrometry dataset")
                
        //
        .def_rw("trend", &RVGAIAmodel_publicist::trend,
                "whether the model includes a polynomial trend")
        .def_rw("degree", &RVGAIAmodel_publicist::degree,
                "degree of the polynomial trend")

        .def_rw("studentt", &RVGAIAmodel_publicist::studentt,
                "use a Student-t distribution for the likelihood (instead of Gaussian)")
        //
        .def_rw("index_from", &RVGAIAmodel_publicist::index_from,
                "what indexing convention to use for the labelling of keplerians, defaults to 1.")
        //
        // RA + Dec
        .def_rw("RA", &RVGAIAmodel_publicist::RA,
                "Right Ascension of the target star (degrees)")
        .def_rw("DEC", &RVGAIAmodel_publicist::DEC,
                "Declination of the target star (degrees)")

        .def_rw("marginalise_baseline", &RVGAIAmodel_publicist::marginalise_baseline,
                "Analytically marginalise da, dd, mua, mud (and accel./jerk) under Gaussian priors")
        .def_rw("marginalise_C", &RVGAIAmodel_publicist::marginalise_C,
                "Analytically marginalise the systemic velocity (Gaussian Cprior)")
        .def("get_conditional_marginalised", &RVGAIAmodel::get_conditional_marginalised)

        //star mass
        .def_rw("star_mass", &RVGAIAmodel_publicist::star_mass,
                "the mass of the central star (Msun)")

        // KO mode
        .def("set_known_object", &RVGAIAmodel::set_known_object)
        .def_prop_ro("known_object", [](RVGAIAmodel &m) { return m.get_known_object(); },
                     "whether the model includes (better) known extra Keplerian curve(s)")
        .def_prop_ro("n_known_object", [](RVGAIAmodel &m) { return m.get_n_known_object(); },
                     "how many known objects")

        // transiting planets
        .def("set_transiting_planet", &RVGAIAmodel::set_transiting_planet)
        .def_prop_ro("transiting_planet", [](RVGAIAmodel &m) { return m.get_transiting_planet(); },
                     "whether the model includes transiting planet(s)")
        .def_prop_ro("n_transiting_planet", [](RVGAIAmodel &m) { return m.get_n_transiting_planet(); },
                     "how many transiting planets")

        
        //
        .def_rw("indicator_correlations", &RVGAIAmodel_publicist::indicator_correlations, 
                "include in the model linear correlations with indicators")

        .def("set_scan_dep_signal", &RVGAIAmodel::set_scan_dep_signal,
                "set whether the model includes a model for potential scan-angle dependent signals")
        .def_prop_ro("scan_dep_signal", [](RVGAIAmodel &m) { return m.get_scan_dep_signal(); },
                     "whether the model includes a model for potential scan-angle dependent signals that could bias towards certain frequencies")
        .def_prop_ro("n_scan_dep_components", [](RVGAIAmodel &m) { return m.get_n_scan_dep_components(); },
                     "how many components of scan-angle harmonics are included")

        .def("set_baseline_model", &RVGAIAmodel::set_baseline_model,
                "set the number of parameters for the baseline astrometric solution, either 5 (the default astrometric solution), 7, or 9 (which include acceleration and jerk terms)")
        .def_prop_ro("n_baseline_params", [](RVGAIAmodel &m) { return m.get_n_baseline_params(); },
                "how many baseline astrometric parameters are included the model")

        // to un/pickle RVGAIAmodel
        .def("__getstate__", [](const RVGAIAmodel &m) 
             {
                return std::make_tuple(m.fix, m.npmax, m.RV_data, m.GAIA_data); 
             })
        .def("__setstate__", 
             [](RVGAIAmodel &m, const std::tuple<bool, int, RVdata&, GAIAdata&> &state)
             {
                new (&m) RVGAIAmodel(
                    std::get<0>(state), // fix
                    std::get<1>(state), // npmax
                    std::get<2>(state), // RVdata
                    std::get<3>(state)  // GAIAdata
                );
             })


        // priors
        .def_prop_rw("Cprior",
            [](RVGAIAmodel &m) { return m.Cprior; },
            [](RVGAIAmodel &m, distribution &d) { m.Cprior = d; },
            "Prior for the systemic velocity")
        .def_prop_rw("J_GAIA_prior",
            [](RVGAIAmodel &m) { return m.J_GAIA_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.J_GAIA_prior = d; },
            "Prior for the extra white noise (jitter) for GAIA data")
        .def_prop_rw("J_RV_prior",
            [](RVGAIAmodel &m) { return m.J_RV_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.J_RV_prior = d; },
            "Prior for the extra white noise (jitter) for RV data")
        .def_prop_rw("nu_GAIA_prior",
            [](RVGAIAmodel &m) { return m.nu_GAIA_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.nu_GAIA_prior = d; },
            "Prior for the degrees of freedom of the Student-t likelihood for GAIA data")
        .def_prop_rw("nu_RV_prior",
            [](RVGAIAmodel &m) { return m.nu_RV_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.nu_RV_prior = d; },
            "Prior for the degrees of freedom of the Student-t likelihood for RV data")
        // .def_prop_rw("star_mass_prior",
        //     [](RVGAIAmodel &m) { return m.star_mass_prior; },
        //     [](RVGAIAmodel &m, distribution &d) { m.star_mass_prior = d; },
        //     "Prior for mass of the central star")
            
        .def_prop_rw("slope_prior",
            [](RVGAIAmodel &m) { return m.slope_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.slope_prior = d; },
            "Prior for the slope")
        .def_prop_rw("quadr_prior",
            [](RVGAIAmodel &m) { return m.quadr_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.quadr_prior = d; },
            "Prior for the quadratic coefficient of the trend")
        .def_prop_rw("cubic_prior",
            [](RVGAIAmodel &m) { return m.cubic_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.cubic_prior = d; },
            "Prior for the cubic coefficient of the trend")

        .def_prop_rw("offsets_prior",
            [](RVGAIAmodel &m) { return m.offsets_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.offsets_prior = d; },
            "Common prior for the between-instrument offsets")
        .def_prop_rw("individual_offset_prior",
            [](RVGAIAmodel &m) { return m.individual_offset_prior; },
            [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.individual_offset_prior = vd; },
            "Common prior for the between-instrument offsets")

        .def_prop_rw("Ak_prior",
            [](RVGAIAmodel &m) { return m.Ak_prior; },
            [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.Ak_prior = vd; },
            "Prior for the amplitudes of scan-angle dependent signals")
        .def_prop_rw("thetak_prior",
            [](RVGAIAmodel &m) { return m.thetak_prior; },
            [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.thetak_prior = vd; },
            "Prior for the phase of scan-angle dependent signals")
        .def_prop_rw("da_prior",
            [](RVGAIAmodel &m) { return m.da_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.da_prior = d; },
            "Prior for the offset in right-ascension (mas)")
        .def_prop_rw("dd_prior",
            [](RVGAIAmodel &m) { return m.dd_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.dd_prior = d; },
            "Prior for the the offset in declination (mas)")
        .def_prop_rw("mua_prior",
            [](RVGAIAmodel &m) { return m.mua_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.mua_prior = d; },
            "Prior for the proper-motion in right-ascension (mas/yr)")
        .def_prop_rw("mud_prior",
            [](RVGAIAmodel &m) { return m.mud_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.mud_prior = d; },
            "Prior for the proper-motion in declination (mas/yr)")
        .def_prop_rw("parallax_prior",
            [](RVGAIAmodel &m) { return m.plx_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.plx_prior = d; },
            "Prior for the parallax")
        .def_prop_rw("accela_prior",
            [](RVGAIAmodel &m) { return m.accela_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.accela_prior = d; },
            "Prior for the proper-acceleration in right-ascension (mas/yr^2)")
        .def_prop_rw("acceld_prior",
            [](RVGAIAmodel &m) { return m.acceld_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.acceld_prior = d; },
            "Prior for the proper-acceleration in declination (mas/yr^2)")
        .def_prop_rw("jerka_prior",
            [](RVGAIAmodel &m) { return m.jerka_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.jerka_prior = d; },
            "Prior for the proper-jerk in right-ascension (mas/yr^3)")
        .def_prop_rw("jerkd_prior",
            [](RVGAIAmodel &m) { return m.jerkd_prior; },
            [](RVGAIAmodel &m, distribution &d) { m.jerkd_prior = d; },
            "Prior for the proper-jerk in declination (mas/yr^3)")

        // known object priors
        // ? should these setters check if known_object is true?
        .def_rw("KO_in_astrometry", &RVGAIAmodel_publicist::KO_in_astrometry, 
                "whether each known object is included in the astrometry model")
        .def_prop_rw("KO_Pprior",
                     [](RVGAIAmodel &m) { return m.KO_Pprior; },
                     [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.KO_Pprior = vd; },
                     "Prior for KO orbital period(s) (days)")
        .def_prop_rw("KO_aprior",
                     [](RVGAIAmodel &m) { return m.KO_aprior; },
                     [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.KO_aprior = vd; },
                     "Prior for KO photocentre semi-major axis(es) (mas)")
        .def_prop_rw("KO_eprior",
                     [](RVGAIAmodel &m) { return m.KO_eprior; },
                     [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.KO_eprior = vd; },
                     "Prior for KO eccentricity(ies)")
        .def_prop_rw("KO_wprior",
                     [](RVGAIAmodel &m) { return m.KO_wprior; },
                     [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.KO_wprior = vd; },
                     "Prior for KO argument(s) of periastron")
        .def_prop_rw("KO_phiprior",
                     [](RVGAIAmodel &m) { return m.KO_phiprior; },
                     [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.KO_phiprior = vd; },
                     "Prior for KO mean anomaly(ies)")
        .def_prop_rw("KO_cosiprior",
                     [](RVGAIAmodel &m) { return m.KO_cosiprior; },
                     [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.KO_cosiprior = vd; },
                     "Prior for cosine of KO inclination(s)")
        .def_prop_rw("KO_Wprior",
                     [](RVGAIAmodel &m) { return m.KO_Wprior; },
                     [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.KO_Wprior = vd; },
                     "Prior for KO longitude(s) of ascending node")

        // Transiting planet priors
        // ? should these setters check if TR is true?
        .def_prop_rw("TR_Pprior",
                     [](RVGAIAmodel &m) { return m.TR_Pprior; },
                     [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.TR_Pprior = vd; },
                     "Prior for TR orbital period(s)")
        .def_prop_rw("TR_aprior",
                     [](RVGAIAmodel &m) { return m.TR_aprior; },
                     [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.TR_aprior = vd; },
                     "Prior for TR photocentre semi-major axis(es) (mas)")
        .def_prop_rw("TR_eprior",
                     [](RVGAIAmodel &m) { return m.TR_eprior; },
                     [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.TR_eprior = vd; },
                     "Prior for TR eccentricity(ies)")
        .def_prop_rw("TR_wprior",
                     [](RVGAIAmodel &m) { return m.TR_wprior; },
                     [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.TR_wprior = vd; },
                     "Prior for TR argument(s) of periastron")
        .def_prop_rw("TR_Tcprior",
                     [](RVGAIAmodel &m) { return m.TR_Tcprior; },
                     [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.TR_Tcprior = vd; },
                     "Prior for TR mean anomaly(ies)")
        .def_prop_rw("TR_cosiprior",
                     [](RVGAIAmodel &m) { return m.TR_cosiprior; },
                     [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.TR_cosiprior = vd; },
                     "Prior for cosine of TR inclination(s)")
        .def_prop_rw("TR_Wprior",
                     [](RVGAIAmodel &m) { return m.TR_Wprior; },
                     [](RVGAIAmodel &m, std::vector<distribution>& vd) { m.TR_Wprior = vd; },
                     "Prior for TR longitude(s) of ascending node")

        // conditional object
        .def_prop_rw("conditional",
                     [](RVGAIAmodel &m) { return m.get_conditional_prior(); },
                     [](RVGAIAmodel &m, RVGAIAConditionalPrior& c) { /* does nothing */ });
}


