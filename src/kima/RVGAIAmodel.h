#pragma once

#include <vector>
#include <memory>
#include <tuple>
#include <typeinfo>
#include "DNest4.h"
#include "Data.h"
#include "ConditionalPrior.h"
#include "utils.h"
#include "kepler.h"
#include "postkepler.h"
#include "AMDstability.h"
#include <Eigen/Dense>

using namespace std;
using namespace DNest4;

// for nanobind
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
namespace nb = nanobind;
using namespace nb::literals;
#include "nb_shared.h"


class KIMA_API RVGAIAmodel
{
    public:
        /// Fix the number of planets? (by default, yes)
        bool fix {true};
        /// Maximum number of planets (by default 1)
        int npmax {1};
        /// RV dataset 
        RVdata RV_data;
        /// Gaia dataset
        GAIAdata GAIA_data;

    protected:
    
        /// use a Student-t distribution for the likelihood (instead of Gaussian)
        bool studentt {false};

        /// whether to print parameters indexing at 0 or 1
        int index_from {1};
    
        // include (better) known extra Keplerian curve(s)? (KO mode!)
//         bool known_object {false};
        // how many known objects
//         int n_known_object {0};

        /// stellar mass (in units of Msun)
        double star_mass {1.0};
        
        /// whether the model includes a polynomial trend
        bool trend {false};
        /// degree of the polynomial trend
        int degree {0};

        /// RA and DEC of target (in degrees)
        double RA = 0.0;
        double DEC = 0.0;

        /// include in the model linear correlations with indicators
        bool indicator_correlations = false;

        /// Analytically marginalise da, dd, mua, mud (+ accel/jerk) under Gaussian priors
        /// (parallax is NOT marginalised: it enters K nonlinearly)
        bool marginalise_baseline {false};
        /// Analytically marginalise the systemic velocity (Cprior must be Gaussian)
        bool marginalise_C {false};
    
    private:
    
        DNest4::RJObject<RVGAIAConditionalPrior> planets =
            DNest4::RJObject<RVGAIAConditionalPrior>(7, npmax, fix, RVGAIAConditionalPrior());
        
        std::vector<double> offsets; // between instruments
            //   std::vector<double>(0, data.number_instruments - 1);
        std::vector<double> jitters; // for each instrument
            //   std::vector<double>(data.number_instruments);

        std::vector<double> betas; // "slopes" for each indicator
            //   std::vector<double>(data.number_indicators);

        double background;
        double slope, quadr=0.0, cubic=0.0;
        double nu_RV;
        double jitter_RV;

        double nu_GAIA;
        double jitter_GAIA;
        
        double da; 
        double dd;
        double mua;
        double mud;
        double plx;

        // Parameters for accelerations if using
        double accela;
        double acceld;
        double jerka;
        double jerkd;

        // Parameters of the scan-angle bias modelling if set
        std::vector<double> Ak;
        std::vector<double> thetak;

        // Parameters for the known object, if set. Use geometric parameters rather than thiele_innes
        // double KO_P, KO_K, KO_e, KO_phi, KO_w;
        std::vector<double> KO_P;
        std::vector<double> KO_a;
        std::vector<double> KO_e;
        std::vector<double> KO_phi;
        std::vector<double> KO_w;
        std::vector<double> KO_cosi;
        std::vector<double> KO_W;

        // Parameters for the transiting planet, if set
        std::vector<double> TR_P;
        std::vector<double> TR_a;
        std::vector<double> TR_e;
        std::vector<double> TR_Tc;
        std::vector<double> TR_w;
        std::vector<double> TR_cosi;
        std::vector<double> TR_W;

        // Vectors to hold the masses of objects inside the orbit of each body
        std::vector<double> KO_Mints;
        std::vector<double> Mints;

        // The signal
        std::vector<double> mu_GAIA;// = the astrometric model
                            //std::vector<double>(GaiaData::get_instance().N());
        
        std::vector<double> mu_RV;// = the radial velocity model
                            //std::vector<double>(GaiaData::get_instance().N());
                            
        void calculate_mu();
        void get_interior_masses();
        void add_known_object();
        void remove_known_object();
        void add_transiting_planet();
        void remove_transiting_planet();

        unsigned int staleness;


    public:
        RVGAIAmodel() {};
        RVGAIAmodel(bool fix, int npmax, RVdata& RV_data, GAIAdata& GAIA_data)
        : fix(fix), npmax(npmax), RV_data(RV_data), GAIA_data(GAIA_data) {
            initialize_from_data(RV_data, GAIA_data);
        };

        void initialize_from_data(RVdata& RVdata, GAIAdata& GAIAdata);
        
        // priors for parameters *not* belonging to the planets
        using distribution = std::shared_ptr<DNest4::ContinuousDistribution>;
        // Prior for the extra white noise (jitter) for GAIA data.
        distribution J_GAIA_prior;
        /// prior for student-t degree of freedom for GAIA data
        distribution nu_GAIA_prior;
        // Prior for the extra white noise (jitter) for RV data.
        distribution J_RV_prior;
        /// prior for student-t degree of freedom for RV data
        distribution nu_RV_prior;

        // ///prior for central star mass, removed to sample in K instead
        // distribution star_mass_prior; 
        
        // priors for RV solution
        /// Prior for the systemic velocity.
        distribution Cprior;
        /// Prior for the slope
        distribution slope_prior;
        /// Prior for the quadratic coefficient of the trend
        distribution quadr_prior;
        /// Prior for the cubic coefficient of the trend
        distribution cubic_prior;
        /// (Common) prior for the between-instrument offsets.
        distribution offsets_prior;
        std::vector<distribution> individual_offset_prior;
        // { (size_t) data.number_instruments - 1 };
        /// no doc.
        distribution betaprior;

        ///Whether to include a model of the scan-angle dependent signal from a close binary (see Holl et al. 2023)
        bool scan_dep_signal {false};
        bool get_scan_dep_signal() { return scan_dep_signal; }
        ///number of components of the scan-angle dependent signal model up to 3?
        size_t n_scan_dep_components {0};
        size_t get_n_scan_dep_components() { return n_scan_dep_components; }
        /// set the number of components
        void set_scan_dep_signal(size_t n_scan_dep_components);

        std::vector<distribution> Ak_prior;
        std::vector<distribution> thetak_prior;

        ///Whether to use an astrometric acceleration solution (i.e. 7-parameter or 9-parameter rather than the default 5-parameter solution)
        bool acceleration {false};
        bool jerk {false};
        size_t n_baseline_params {5};
        size_t get_n_baseline_params() { return n_baseline_params; }
        void set_baseline_model(size_t n_baseline_params);
        
        distribution accela_prior;
        distribution acceld_prior;
        distribution jerka_prior;
        distribution jerkd_prior;
        
        //priors for astrometric solution
        distribution da_prior;
        distribution dd_prior;
        distribution mua_prior;
        distribution mud_prior;
        distribution plx_prior;

        std::vector<distribution> baseline_priors() const;
        void baseline_design_row(size_t i, double* x) const;
        double marginalised_log_likelihood_GAIA() const;
        double marginalised_log_likelihood_RV() const;

        /// Conditional Gaussian posterior (mean, covariance) of the marginalised
        /// parameters, ordered [vsys (if marginalise_C), da, dd, mua, mud, (accela, acceld, (jerka, jerkd))]
        std::tuple<std::vector<double>, std::vector<std::vector<double>>>
        get_conditional_marginalised(std::vector<double> parameters);

        /* KO mode! */
        
        bool known_object {false};
        bool get_known_object() { return known_object; }

        /// how many known objects
        size_t n_known_object {0};
        size_t get_n_known_object() { return n_known_object; }

        void set_known_object(size_t known_object);
        // priors for KO mode!
        std::vector<distribution> KO_Pprior;
        std::vector<distribution> KO_aprior;
        std::vector<distribution> KO_eprior;
        std::vector<distribution> KO_phiprior;
        std::vector<distribution> KO_wprior;
        std::vector<distribution> KO_cosiprior;
        std::vector<distribution> KO_Wprior;

        /* Transiting planets! */

        /// include extra Keplerian curve(s) for transiting planet(s)?
        bool transiting_planet {false};
        bool get_transiting_planet() { return transiting_planet; }

        /// how many transiting planets
        size_t n_transiting_planet {0};
        size_t get_n_transiting_planet() { return n_transiting_planet; }

        void set_transiting_planet(size_t transiting_planet);

        std::vector<distribution> TR_Pprior;
        std::vector<distribution> TR_aprior;
        std::vector<distribution> TR_eprior;
        std::vector<distribution> TR_Tcprior;
        std::vector<distribution> TR_wprior;
        std::vector<distribution> TR_cosiprior;
        std::vector<distribution> TR_Wprior;
        

        RVGAIAConditionalPrior* get_conditional_prior() {
            return planets.get_conditional_prior();
        }
        void set_conditional_prior(const RVGAIAConditionalPrior &conditional) {
            planets = DNest4::RJObject<RVGAIAConditionalPrior>(7, npmax, fix, conditional);
        }

        /// @brief Generate a point from the prior.
        void from_prior(DNest4::RNG& rng);
        
        /// @brief Set the default priors
        void setPriors();
        
        /// @brief Save the setup of this model
        void save_setup();

        /// @brief Do Metropolis-Hastings proposals.
        double perturb(DNest4::RNG& rng);

        /// @brief log-likelihood function
        double log_likelihood() const;
        
        /// @brief Get the log-likelihood for a set of parameters
        double get_log_likelihood(std::vector<double>);

        // Print parameters to stream
        void print(std::ostream& out) const;

        // Return string with column information
        std::string description() const;

        // Directory where the model runs
        std::string directory = "";

};

