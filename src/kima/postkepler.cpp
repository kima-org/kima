#include "postkepler.h"

using namespace brandt;

constexpr double c_light = 299792458;         // m/s
constexpr double G = 6.6743e-11;              // m^3 kg^-1 s^-2
constexpr double Msun = 1.988409870698051e30; // kg
constexpr double days = 24 * 3600;            // s
constexpr double AU = 149597870700.0;         // m
constexpr double sectoyr = 365.25 * days;
constexpr double mjupiter_per_msun = 1047.5655;

namespace postKep
{
    // Convert the observed sidereal period to the anomalistic period
    // p_obs in days and wdot in arcsec/year
    double period_correction(double p_obs, double wdot)
    {
        return p_obs * (1 + wdot * M_PI / 3600 / 180 / 365.25 * p_obs / TWO_PI);
    }
    
    // Advance the argument of periastron from Tp to ti
    // w in radians, wdot in arcsec/year, and times in days
    double change_omega(double w, double wdot, double ti, double Tp)
    {
        double dw = wdot * (ti - Tp) * M_PI / 3600 / 180 / 365.25;
        return w + dw;
    }
    
    // Calculate the primary-star RV semi-amplitude in m/s
    // Masses in solar masses, P in days
    inline double semiamp(double M0, double M1, double P, double ecc)
    {
        double m1 = M1 * 1047.5655; // in jupiter mass
        double m01 = (M0 + M1);     // in solar mass

        return 28.4329 * pow((1 - ecc*ecc), -0.5) * m1 * pow(m01, -2.0 / 3) * pow(P / 365.25, -1.0 / 3);
    }

    // Residual between the predicted and supplied RV semi-amplitudes [m/s]
    inline double f_M(double K, double M0, double M1, double P, double ecc)
    {
        return semiamp(M0, M1, P, ecc) - K;
    }

    // Derivative of the RV semi-amplitude with respect to the companion mass
    inline double f_dash_M(double K, double M0, double M1, double P, double ecc)
    {
        const double total_mass = M0 + M1;
        const double scale = 28.4329 * pow(1 - ecc*ecc, -0.5) * pow(P / 365.25, -1.0 / 3);
        return scale * mjupiter_per_msun * pow(total_mass, -5.0 / 3) * (M0 + M1 / 3);
    }

    // Infer the secondary RV amplitude by solving for its mass
    inline double get_K2_v2(double K1, double M, double P, double ecc, double Kprec)
    {
        if (!(K1 > 0.0) || !(M > 0.0) || !(P > 0.0) ||
            !(ecc >= 0.0 && ecc < 1.0) || !(Kprec > 0.0)) {
            throw std::invalid_argument("Invalid parameters in get_K2_v2");
        }

        double lower = 0.0;
        double upper = std::max(1e-12, (K1 / 28.4329)
            * sqrt(1.0 - ecc * ecc) * pow(M, 2.0 / 3.0)
            * pow(P / 365.25, 1.0 / 3.0) / mjupiter_per_msun * 2.0);

        // Establish a bracket before using safeguarded Newton iterations
        for (int i = 0; i < 100 && semiamp(M, upper, P, ecc) < K1; ++i) {
            upper *= 2.0;
        }
        if (!std::isfinite(upper) || semiamp(M, upper, P, ecc) < K1) {
            throw std::runtime_error("Could not bracket the secondary mass");
        }

        double mass2 = 0.5 * (lower + upper);
        for (int i = 0; i < 100; ++i) {
            const double residual = semiamp(M, mass2, P, ecc) - K1;
            if (std::abs(residual) <= Kprec) {
                return K1 * M / mass2;
            }

            if (residual > 0.0) upper = mass2;
            else lower = mass2;

            const double derivative = f_dash_M(K1, M, mass2, P, ecc);
            double candidate = mass2 - residual / derivative;
            if (!std::isfinite(candidate) || candidate <= lower || candidate >= upper) {
                candidate = 0.5 * (lower + upper);
            }
            mass2 = candidate;
        }
        throw std::runtime_error("Secondary-mass solver did not converge");
    }

    // Bisection alternative; returns the inferred secondary RV amplitude
    inline double get_K2_v1(double K1, double M, double P, double ecc)
    {
        if (!(K1 > 0.0) || !(M > 0.0) || !(P > 0.0) || !(ecc >= 0.0 && ecc < 1.0)) {
            throw std::invalid_argument("Invalid parameters in get_K2_v1");
        }

        double lower = 0.0;
        double upper = (K1 / 28.4329) * std::sqrt(1.0 - ecc * ecc)
                     * std::pow(M, 2.0 / 3.0) * std::pow(P / 365.25, 1.0 / 3.0)
                     / mjupiter_per_msun;
        upper = std::max(upper, 1e-12);
        while (semiamp(M, upper, P, ecc) < K1) upper *= 2.0;

        double mass2 = 0.5 * upper;
        for (int i = 0; i < 200; ++i) {
            mass2 = 0.5 * (lower + upper);
            const double residual = semiamp(M, mass2, P, ecc) - K1;
            if (std::abs(residual) <= 50.0) return K1 * M / mass2;
            if (residual > 0.0) upper = mass2;
            else lower = mass2;
        }
        throw std::runtime_error("Bisection secondary-mass solver did not converge");
    }

    // Light-travel-time contribution to the radial velocity [m/s]
    inline double light_travel_time(double K1, double sinf, double cosf, double w, double ecc)
    {
        double delta_LT = K1*K1 * pow(sinf * cos(w) + cosf * sin(w), 2.0) * (1 + ecc * cosf) / c_light;
        return delta_LT;
    }

    // Transverse-Doppler contribution to the radial velocity [m/s]
    inline double transverse_doppler(double K1, double sinf, double cosf, double ecc, double cosi)
    {
        double sini_2 = 1.0 - cosi * cosi;
        double delta_TD = K1*K1 * (1 + ecc * cosf - (1 - ecc*ecc) / 2) / (c_light * sini_2);
        return delta_TD;
    }
    
    // Gravitational-redshift contribution to the radial velocity [m/s]
    inline double gravitational_redshift(double K1, double K2, double sinf, double cosf, double ecc, double cosi)
    {
        double sini_2 = 1.0 - cosi * cosi;
        double delta_GR = K1 * (K1 + K2) * (1 + ecc * cosf) / (c_light * sini_2);

        return delta_GR;
    }
    
    // Tidal-distortion contribution to the radial velocity [m/s]
    // Radii and masses in solar units; P in days
    inline double v_tide(double R1, double M1, double M2, double P, double sinf, double cosf, double w, double cosi)
    {
        double phi_0 = M_PI/2 - w;
        double sini_2 = 1.0 - cosi*cosi;
        
        return 1184*M2/(M1*(M1+M2))*pow(R1,4.0)*pow(P,-3.0)*sini_2 * 2*(sinf*cos(phi_0) - sin(phi_0)*cosf)*(cosf*cos(phi_0) + sinf*sin(phi_0));
    }
    
    // Apply relativistic and tidal RV terms using an already determined
    // companion mass
    inline double post_Newtonian_cached(
        double K1, double K2, double sinf, double cosf, double ecc, double w, 
        double P, double cosi, double M1, double M2, double R1, 
        bool GR, bool Tid)
    {
        double correction = 0.0;
        if (Tid) {
            if (R1 < 0.01) R1 = std::pow(M1, 0.8);
            correction += v_tide(R1, M1, M2, P, sinf, cosf, w, cosi);
        }
        if (GR) {
            correction += light_travel_time(K1, sinf, cosf, w, ecc)
                        + transverse_doppler(K1, sinf, cosf, ecc, cosi)
                        + gravitational_redshift(K1, K2, sinf, cosf, ecc, cosi);
        }
        return correction;
    }

    // Calculate single-lined post-Keplerian corrections; infer M2 if it is unspecified
    double post_Newtonian(
        double K1, double sinf, double cosf, double ecc, double w, double P, 
        double cosi, double M1, double M2, double R1, bool GR, bool Tid, double Kprec)
    {
        if (!GR && !Tid) return 0.0;
        const double K2 = (M2 > 0.01) ? K1 * M1 / M2
                                      : get_K2_v2(K1, M1, P, ecc, Kprec);
        if (M2 <= 0.01) 
            M2 = K1 * M1 / K2;

        return post_Newtonian_cached(K1, K2, sinf, cosf, ecc, w, P, cosi,
                                     M1, M2, R1, GR, Tid);
    }

    std::tuple<double, double> post_Newtonian_sb2(
        double K1, double K2, double sinf, double cosf, double ecc, double w,
        double P, double cosi, double q, double R1, double R2, bool GR, bool Tid)
    {

        double v1 = 0.0;
        double v2 = 0.0;
        double sin2i = 1.0 - cosi*cosi;
        //calculate masses
        double M1 = P * days * pow(K2,3.0) * pow((1 - pow(ecc,2.0)),1.5) * pow((1 + q),2.0) / pow(sin2i,1.5) / (TWO_PI * G)/Msun;
        double M2 = M1 * q;
        if (Tid)
        {
            if (R1 <0.01)
            {
                R1 = pow(M1,0.8);
            }
            if (R2 <0.01)
            {
                R2 = pow(M2,0.8);
            }
            double delta_v_tide1 = v_tide(R1, M1, M2, P, sinf, cosf, w, cosi);
            v1 = v1 + delta_v_tide1;
            double delta_v_tide2 = v_tide(R2, M2, M1, P, sinf, cosf, w - M_PI, cosi);
            v2 = v2 + delta_v_tide2;
        }
        if (GR)
        {
            double delta_LT = light_travel_time(K1, sinf, cosf, w, ecc);
            double delta_TD = transverse_doppler(K1, sinf, cosf, ecc, cosi);
            double delta_GR = gravitational_redshift(K1, K2, sinf, cosf, ecc, cosi);
            v1 = v1 + delta_LT + delta_TD + delta_GR;

            double delta_LT2 = light_travel_time(K2, sinf, cosf, w - M_PI, ecc);
            double delta_TD2 = transverse_doppler(K2, sinf, cosf, ecc, cosi);
            double delta_GR2 = gravitational_redshift(K2, K1, sinf, cosf, ecc, cosi);
            v2 = v2 + delta_LT2 + delta_TD2 + delta_GR2;
        }
    
        return { v1, v2 };
    }
    
    //
    std::vector<double> keplerian_prec(const std::vector<double> &t, const double &P,
                                  const double &K, const double &ecc,
                                  const double &w, const double &wdot, const double &M0,
                                  const double &M0_epoch, const double &cosi, const double &M1, const double &M2, 
                                  const double &R1, bool GR, bool Tid, double Kprec)
    {
        // allocate RVs
        std::vector<double> rv(t.size());
        
        
        // mean motion and time of periastron, once per orbit
        const double n = TWO_PI / P;
        const double Tp = M0_epoch - P * M0 / TWO_PI;

        double K2 = 0.0;
        double M2_eff = M2;
        if (GR || Tid) {
            K2 = (M2_eff > 0.01) ? K * M1 / M2_eff
                                 : get_K2_v2(K, M1, P, ecc, Kprec);
            if (M2_eff <= 0.01) 
                M2_eff = K * M1 / K2;
        }

        // brandt solver calculations, once per orbit
        double bounds[13];
        double EA_tab[6 * 13];
        brandt::get_bounds(bounds, EA_tab, ecc);

        for (size_t i = 0; i < t.size(); i++)
        {
            double w_t = change_omega(w, wdot, t[i], Tp);
            // sin and cos of argument of periastron
            double sinw, cosw;
            sincos(w_t, &sinw, &cosw);
            
            double sinEf, cosEf;
            double M = n * (t[i] - M0_epoch) + M0;
            brandt::solver_fixed_ecc(bounds, EA_tab, M, ecc, &sinEf, &cosEf);
            brandt::to_f(ecc, 1-ecc, &sinEf, &cosEf);
            
            double vrad = K * (cosw * (cosEf + ecc) - sinw * sinEf);

            const double v_correction = (GR || Tid)
                ? postKep::post_Newtonian_cached(K, K2, sinEf, cosEf, ecc, w_t, P, cosi,
                                                 M1, M2_eff, R1, GR, Tid)
                : 0.0;

            rv[i] = vrad + v_correction;
      }

      return rv;
    }
    
    std::tuple<std::vector<double>, std::vector<double>> keplerian_prec_sb2(const std::vector<double> &t, const double &P,
                                  const double &K, const double &q, const double &ecc,
                                  const double &w, const double &wdot, const double &M0,
                                  const double &M0_epoch, const double &cosi, 
                                  const double &R1, const double &R2, bool GR, bool Tid)
    {
        // allocate RVs
        std::vector<double> rv1(t.size());
        std::vector<double> rv2(t.size());
        
        
        // mean motion, once per orbit
        const double n = 2. * M_PI / P;
        const double Tp = M0_epoch - P * M0 / TWO_PI;

        // brandt solver calculations, once per orbit
        double bounds[13];
        double EA_tab[6 * 13];
        brandt::get_bounds(bounds, EA_tab, ecc);

        for (size_t i = 0; i < t.size(); i++)
        {
            double w_t = change_omega(w, wdot, t[i], Tp);
            // sin and cos of argument of periastron
            double sinw, cosw;
            sincos(w_t, &sinw, &cosw);
            
            double sinEf, cosEf;
            double M = n * (t[i] - M0_epoch) + M0;
            brandt::solver_fixed_ecc(bounds, EA_tab, M, ecc, &sinEf, &cosEf);
            brandt::to_f(ecc, 1-ecc, &sinEf, &cosEf);

            double vrad1 = K * (cosw * (cosEf + ecc) - sinw * sinEf);
            double vrad2 = K/q * (-cosw * (cosEf + ecc) + sinw * sinEf);

            auto [v_correction1, v_correction2] = postKep::post_Newtonian_sb2(K, K / q, sinEf, cosEf, ecc, w_t, P, cosi, q, R1, R2, GR, Tid);

            rv1[i] = vrad1 + v_correction1;
            rv2[i] = vrad2 + v_correction2;
      }

      return {rv1, rv2};
    }
}

namespace MassConv
{
    // Convert component masses and inclination to RV semi-amplitude [m/s]
    double SemiAmp(double P, double ecc, double M0, double M1, double cosi)
    {
        double sini = sqrt(1.0 - cosi * cosi);
        double K = pow(TWO_PI * G / (P * 24 * 3600), 1.0 / 3) * M1 * Msun * sini * pow((M0 + M1) * Msun, -2.0 / 3) * pow((1 - ecc*ecc), -0.5);
        return K;
    }
    // Astrometric primary semi-major axis for a dark companion [same units as plx]
    double SemiPhotPl(double P, double M0, double M1, double plx)
    {
        double a0 = plx * pow((P / 365.25), 2.0 / 3) * pow((M0 + M1), 1.0 / 3) * (M1 / (M0 + M1));
        return a0;
    }
    // Astrometric photocentre semi-major axis including the light ratio eps
    double SemiPhotSt(double P, double M0, double M1, double plx, double eps)
    {
        double a0 = plx * pow((P / 365.25), 2.0 / 3) * pow((M0 + M1), 1.0 / 3) * (M1 / (M0 + M1) - eps / (1 + eps));
        return a0;
    }
    // Convert RV semi-amplitude to astrometric semi-major axis
    double SemiPhotfromK(double P, double K, double ecc, double cosi, double plx)
    {
        double sini = sqrt(1 - cosi*cosi);
        double a0 = plx * P/365.25 * K/AU*sectoyr * sqrt(1 - ecc*ecc) /(TWO_PI * sini);
        return a0;
    }
    // Convert astrometric semi-major axis to RV semi-amplitude [m/s]
    double KfromSemiPhot(double P, double a0, double ecc, double cosi, double plx)
    {
        if (P == 0.0) return 0.0;

        double sini = sqrt(1 - cosi*cosi);
        return a0 * (TWO_PI * sini) * pow(1 - ecc*ecc, -0.5) / (plx * P / 365.25) * AU / sectoyr;
    }
}

auto KEPLERIAN_PREC_DOC = R"D(
Calculate the Keplerian curve of the orbit of a dark companion around a star at
times `t` with post-Keplerian additions. Suited to the orbit of a close binary star.

Args:
    t (array):
        Times at which to calculate the Keplerian function
    P (float):
        Orbital period [days]
    K (float):
        Semi-amplitude
    ecc (float):
        Orbital eccentricity
    w (float):
        Argument of pericentre [rad]
    wdot (float):
        Pericentre precession rate [arcsecs/year]
    M0 (float):
        Mean anomaly at the epoch [rad]
    M0_epoch (float):
        Reference epoch for the mean anomaly (M=0 at this time) [days]
    cosi (float):
        Cosine of the inclination angle of the orbit (=0 for an edge-on orbit)
    M1 (float):
        Mass of primary star [Msun]
    M2 (float):
        Mass of secondary star [Msun]
    R1 (float):
        Radius of primary star [Rsun] If not specfied and tidal correction
        included the relation R = M^0.8 will be used.
    GR (bool):
        Whether to include the radial velocity corrections from General Relativity
        (Transverse Doppler, Light Travel-Time, and Graviatational Redshift)
    Tid (bool):
        Whether to include the radial velocity correction from Tides 
        (only suitable for circular orbits)
    Kprec (float):
        What precision in m/s to calculate K2 to for the relativistic 
        correction (defaults to 50 m/s) 

Returns:
    v (array):
        Keplerian function with potential corrections evaluated at input times `t`
)D";

auto KEPLERIAN_PREC_SB2_DOC = R"D(
Calculate the Keplerian curve a double-lined binary star at times `t` with 
post-Keplerian additions. Suited to the orbit of a close double-lined binary stars.
Masses of the individual stars do not need to be provided as they can be 
calculated, but knowledge of the inclination of the system is important to be 
able to make use of the corrections.

Args:
    t (array):
        Times at which to calculate the Keplerian function
    P (float):
        Orbital period [days]
    K (float):
        Semi-amplitude
    q (float):
        Binary mass ratio (defined as M2/M1)
    ecc (float):
        Orbital eccentricity
    w (float):
        Argument of pericentre [rad]
    wdot (float):
        Pericentre precession rate [arcsecs/year]
    M0 (float):
        Mean anomaly at the epoch [rad]
    M0_epoch (float):
        Reference epoch for the mean anomaly (M=0 at this time) [days]
    cosi (float):
        Cosine of the inclination angle of the orbit (=0 for an edge-on orbit)
    R1 (float):
        Radius of primary star [Rsun] If not specfied and tidal correction included the relation R = M^0.8 will be used.
    R2 (float):
        Radius of secondary star [Rsun] If not specfied and tidal correction included the relation R = M^0.8 will be used.
    GR (bool):
        Whether to include the radial velocity corrections from General Relativity (Transverse Doppler, Light Travel-Time, and Graviatational Redshift)
    Tid (bool):
        Whether to include the radial velocity correction from Tides (only suitable for circular orbits)

Returns:
    rv1 (array):
        Keplerian function for the radial velocity of the primary star in the binary orbit, with potential corrections, evaluated at input times `t`
    rv2 (array):
        Keplerian function for the radial velocity of the secondary star in the binary orbit, with potential corrections, evaluated at input times `t`
)D";


NB_MODULE(postkepler, m) {
    // m.def("post_keplerian", &postKep::keplerian_prec,
    //       "t"_a, "P"_a, "K"_a, "ecc"_a, "w"_a, "wdot"_a, "M0"_a, "M0_epoch"_a,"cosi"_a, "M1"_a, "M2"_a, "R1"_a, "GR"_a, "Tid"_a);
    m.def("period_correction", &postKep::period_correction,
          "Pobs"_a, "wdot"_a,
          "Convert the observed sidereal period to the anomalistic period. p_obs in days and wdot in arcsec/year");

    m.def("post_keplerian", [](
        const std::vector<double> &t, 
        const double &P, const double &K, const double &ecc,
        const double &w, const double &wdot, const double &M0,
        const double &M0_epoch, const double &cosi, 
        const double &M1, const double &M2, const double &R1, 
        bool GR, bool Tid, double Kprec)
    {
        size_t size = t.size();
        struct Temp { std::vector<double> v; };
        Temp *temp = new Temp();
        temp->v = postKep::keplerian_prec(t, P, K, ecc, w, wdot, M0, M0_epoch, cosi, M1, M2, R1, GR, Tid, Kprec);
        nb::capsule owner(temp, [](void *p) noexcept { delete (Temp *) p; });
        return nb::ndarray<nb::numpy, double>(temp->v.data(), {size}, owner);
    }, 
    "t"_a, "P"_a, "K"_a, "ecc"_a, "w"_a, "wdot"_a, "M0"_a, "M0_epoch"_a, 
    "cosi"_a, "M1"_a, "M2"_a, "R1"_a, "GR"_a, "Tid"_a, "Kprec"_a, 
    KEPLERIAN_PREC_DOC);

    // m.def("post_keplerian_sb2", &postKep::keplerian_prec_sb2,
    //       "t"_a, "P"_a, "K"_a, "q"_a, "ecc"_a, "w"_a, "wdot"_a, "M0"_a, "M0_epoch"_a,"cosi"_a, "R1"_a, "R2"_a, "GR"_a, "Tid"_a);
    
    m.def("post_keplerian_sb2", [](
        const std::vector<double> &t, 
        const double &P, const double &K, const double &q, const double &ecc,
        const double &w, const double &wdot, const double &M0, const double &M0_epoch, 
        const double &cosi, const double &R1, const double &R2, 
        bool GR, bool Tid)
    {
        size_t size = t.size();
        auto [rv1, rv2] = postKep::keplerian_prec_sb2(t, P, K, q, ecc, w, wdot, M0, M0_epoch, cosi, R1, R2, GR, Tid);
        struct Temp { 
            std::vector<double> rv1; 
            std::vector<double> rv2;
        };
        Temp *temp = new Temp();
        temp->rv1 = rv1;
        temp->rv2 = rv2;
        nb::capsule owner(temp, [](void *p) noexcept { delete (Temp *) p; });
        return std::make_tuple(
            nb::ndarray<nb::numpy, double>(temp->rv1.data(), {size}, owner),
            nb::ndarray<nb::numpy, double>(temp->rv2.data(), {size}, owner)
        );
    }, 
    "t"_a, "P"_a, "K"_a, "q"_a, "ecc"_a, "w"_a, "wdot"_a, "M0"_a, "M0_epoch"_a, 
    "cosi"_a, "R1"_a, "R2"_a, "GR"_a, "Tid"_a, 
    KEPLERIAN_PREC_SB2_DOC);

    m.def("a0fromK", &MassConv::SemiPhotfromK,
          "P"_a, "K"_a, "ecc"_a, "cosi"_a, "plx"_a,
          "Convert RV semi-amplitude to astrometric semi-major axis");
    
    m.def("Kfroma0", &MassConv::KfromSemiPhot, 
          "P"_a, "a0"_a, "ecc"_a, "cosi"_a, "plx"_a,
          "Convert astrometric semi-major axis to RV semi-amplitude [m/s]");

}