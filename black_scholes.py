import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.interpolate import griddata, RectBivariateSpline
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from dataclasses import dataclass
import json
import warnings
warnings.filterwarnings('ignore')

# ======================== BLACK-SCHOLES CORE ENGINE ========================

class BlackScholesEngine:
    """Moteur Black-Scholes robuste avec Greeks et Implied Vol"""
    
    @staticmethod
    def bs_price(S, K, T, r, sigma, option='call'):
        """Calcul vectorisé du prix BS (call/put)"""
        S = np.asarray(S, dtype=float)
        K = np.asarray(K, dtype=float)
        T = np.asarray(T, dtype=float)
        sigma = np.asarray(sigma, dtype=float)
        r = np.asarray(r, dtype=float)
        
        eps = 1e-12
        T = np.maximum(T, eps)
        sigma = np.maximum(sigma, eps)
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option == 'call':
            price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        else:
            price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        
        return price
    
    @staticmethod
    def bs_greeks(S, K, T, r, sigma, option='call', unit='annual'):
        """Calcul vectorisé des Grecs"""
        S = np.asarray(S, dtype=float)
        K = np.asarray(K, dtype=float)
        T = np.asarray(T, dtype=float)
        sigma = np.asarray(sigma, dtype=float)
        r = np.asarray(r, dtype=float)
        
        eps = 1e-12
        T = np.maximum(T, eps)
        sigma = np.maximum(sigma, eps)
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        pdf_d1 = norm.pdf(d1)
        cdf_d1 = norm.cdf(d1)
        cdf_d2 = norm.cdf(d2)
        
        # Delta
        if option == 'call':
            delta = cdf_d1
        else:
            delta = cdf_d1 - 1.0
        
        # Gamma (identique calls/puts)
        gamma = pdf_d1 / (S * sigma * np.sqrt(T))
        
        # Vega (par 1 vol unit)
        vega = S * pdf_d1 * np.sqrt(T)
        
        # Theta (annualisé)
        if option == 'call':
            theta = -(S * pdf_d1 * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * cdf_d2
        else:
            theta = -(S * pdf_d1 * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)
        
        # Rho
        if option == 'call':
            rho = K * T * np.exp(-r * T) * cdf_d2
        else:
            rho = -K * T * np.exp(-r * T) * norm.cdf(-d2)
        
        if unit == 'daily':
            theta = theta / 252.0
        
        return {
            'delta': delta,
            'gamma': gamma,
            'vega': vega,
            'theta': theta,
            'rho': rho
        }
    
    @staticmethod
    def implied_vol_scalar(mkt_price, S, K, T, r, option='call', tol=1e-9, maxiter=200):
        """Calcul IV scalaire via bisection"""
        mkt_price = float(mkt_price)
        S = float(S)
        K = float(K)
        T = float(max(T, 1e-12))
        r = float(r)
        
        # Limites d'arbitrage
        if option == 'call':
            lower = max(0.0, S - K * np.exp(-r * T))
            upper = S
        else:
            lower = max(0.0, K * np.exp(-r * T) - S)
            upper = K * np.exp(-r * T)
        
        if mkt_price < lower - 1e-12 or mkt_price > upper + 1e-12:
            return np.nan
        
        if abs(mkt_price - lower) < 1e-12:
            return 0.0
        
        # Bisection
        lo = 1e-12
        hi = 5.0
        
        for _ in range(maxiter):
            mid = 0.5 * (lo + hi)
            price_mid = float(BlackScholesEngine.bs_price(S, K, T, r, mid, option=option))
            
            if price_mid > mkt_price:
                hi = mid
            else:
                lo = mid
            
            if abs(price_mid - mkt_price) < tol:
                return mid
        
        return 0.5 * (lo + hi)
    
    @staticmethod
    def implied_vol_vector(mkt_prices, S, Ks, Ts, r, option='call'):
        """Calcul IV vectorisé"""
        mkt_prices = np.asarray(mkt_prices, dtype=float)
        Ks = np.asarray(Ks, dtype=float)
        Ts = np.asarray(Ts, dtype=float)
        out = np.empty_like(mkt_prices, dtype=float)
        
        for i, p in enumerate(mkt_prices):
            out[i] = BlackScholesEngine.implied_vol_scalar(
                p, S, Ks[i], Ts[i], r, option=option
            )
        
        return out


# ======================== IV SURFACE BUILDER ========================

class IVSurfaceBuilder:
    """Construction et interpolation de la surface IV"""
    
    def __init__(self, mkt_quotes_df, S, r=0.01, option='call', method='spline'):
        """
        mkt_quotes_df: DataFrame avec colonnes ['K', 'T', 'price']
        S: spot price
        r: risk-free rate
        """
        self.S = S
        self.r = r
        self.option = option
        self.method = method
        
        # Calcul IVs depuis les prix marché
        Ks = mkt_quotes_df['K'].values
        Ts = mkt_quotes_df['T'].values
        prices = mkt_quotes_df['price'].values
        
        sigs = BlackScholesEngine.implied_vol_vector(prices, S, Ks, Ts, r, option=option)
        
        # Filtrer les NaN
        mask = ~np.isnan(sigs)
        self.Ks_raw = Ks[mask]
        self.Ts_raw = Ts[mask]
        self.sigs_raw = sigs[mask]
        
        # Créer la grille
        k_min = max(0.5 * min(self.Ks_raw), 0.7 * self.S)
        k_max = min(1.5 * max(self.Ks_raw), 1.5 * self.S)
        self.grid_K = np.linspace(k_min, k_max, 60)
        self.grid_T = np.linspace(max(1e-4, min(self.Ts_raw)), max(self.Ts_raw), 60)
        
        # Interpolation
        self._build_interpolator()
    
    def _build_interpolator(self):
        """Construire la fonction d'interpolation IV"""
        KK, TT = np.meshgrid(self.grid_K, self.grid_T)
        points = np.vstack([self.Ks_raw, self.Ts_raw]).T
        
        # Interpolation initiale
        IV_grid = griddata(points, self.sigs_raw, (KK, TT), method='cubic')
        
        # Fallback si NaN
        if np.any(np.isnan(IV_grid)):
            IV_grid = griddata(points, self.sigs_raw, (KK, TT), method='linear')
        
        self.IV_grid = IV_grid
        
        # Fonction d'interpolation
        def iv_interp(Kq, Tq):
            Kq = np.asarray(Kq, dtype=float)
            Tq = np.asarray(Tq, dtype=float)
            pts = np.vstack([Kq.flatten(), Tq.flatten()]).T
            vals = griddata(points, self.sigs_raw, pts, method='cubic')
            nanmask = np.isnan(vals)
            if np.any(nanmask):
                vals[nanmask] = griddata(points, self.sigs_raw, pts[nanmask], method='linear')
            return vals.reshape(Kq.shape)
        
        self.iv_interp = iv_interp
    
    def get_iv(self, K, T):
        """Récupérer IV pour un strike et une matérité"""
        return self.iv_interp(K, T)
    
    def term_structure(self, K_ref, Ts_sample):
        """IV moyen par matérité"""
        strikes = np.linspace(0.8*K_ref, 1.2*K_ref, 20)
        out = {}
        for T in Ts_sample:
            Ks = np.full_like(strikes, K_ref, dtype=float)
            Ts = np.full_like(strikes, T, dtype=float)
            ivs = self.get_iv(Ks, Ts)
            out[float(T)] = float(np.nanmean(ivs))
        return out
    
    def volatility_skew(self, K_ref, T, strikes_offset_pct=[-0.2, -0.1, 0.0, 0.1, 0.2]):
        """Skew pour une matérité donnée"""
        strikes = [K_ref * (1 + pct) for pct in strikes_offset_pct]
        Ks = np.array(strikes)
        Ts = np.full_like(Ks, T, dtype=float)
        ivs = self.get_iv(Ks, Ts)
        return {round(k, 2): float(iv) for k, iv in zip(strikes, ivs)}
    
    def plot_surface_3d(self):
        """Tracer la surface 3D"""
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        KK, TT = np.meshgrid(self.grid_K, self.grid_T)
        ax.plot_surface(KK, TT, np.nan_to_num(self.IV_grid), cmap='viridis')
        ax.set_xlabel('Strike (K)')
        ax.set_ylabel('Time to Expiry (Years)')
        ax.set_zlabel('Implied Volatility')
        ax.set_title('Implied Volatility Surface')
        return fig
    
    def plot_contours(self):
        """Tracer les contours IV"""
        fig, ax = plt.subplots(figsize=(10, 6))
        KK, TT = np.meshgrid(self.grid_K, self.grid_T)
        cs = ax.contourf(KK, TT, np.nan_to_num(self.IV_grid), levels=20, cmap='viridis')
        ax.scatter(self.Ks_raw, self.Ts_raw, c='red', s=30, edgecolors='black', label='Market Points')
        ax.set_xlabel('Strike (K)')
        ax.set_ylabel('Time to Expiry (Years)')
        ax.set_title('IV Surface - Contours')
        fig.colorbar(cs, ax=ax, label='Implied Vol')
        ax.legend()
        return fig


# ======================== PORTFOLIO & STRATEGIES ========================

class PortfolioManager:
    """Gestion du portefeuille"""
    
    def __init__(self, capital=100000):
        self.capital = capital
        self.positions = []
    
    def add_position(self, pos_dict):
        self.positions.append(pos_dict)
    
    def calculate_greeks(self):
        """Calcul des Grecs du portefeuille"""
        total = {'delta': 0, 'gamma': 0, 'vega': 0, 'theta': 0}
        for pos in self.positions:
            mult = 1 if pos['side'] == 'long' else -1
            for greek in total:
                total[greek] += pos['greeks'][greek] * pos['qty'] * mult
        return total
    
    def print_summary(self):
        """Résumé du portefeuille"""
        greeks = self.calculate_greeks()
        print("\n" + "="*70)
        print("PORTFOLIO SUMMARY")
        print("="*70)
        print(f"Capital: ${self.capital:,.2f}")
        print(f"Positions: {len(self.positions)}")
        print(f"\nPortfolio Greeks:")
        print(f"  Delta:  {greeks['delta']:+.4f}")
        print(f"  Gamma:  {greeks['gamma']:+.6f}")
        print(f"  Vega:   {greeks['vega']:+.2f}")
        print(f"  Theta:  {greeks['theta']:+.4f} (daily)")
        
        for i, pos in enumerate(self.positions, 1):
            print(f"\n{i}. {pos['instrument']} - {pos['strategy']}")
            print(f"   {pos['side'].upper()} {pos['type'].upper()} | Strike: {pos['K']:.2f} | Qty: {pos['qty']}")
        print("="*70)


# ======================== DEMO TRADING SYSTEM ========================

def run_index_trading_demo():
    """Démo complète du système"""
    
    print("\n" + "🔷"*35)
    print("BLACK-SCHOLES ADVANCED TRADING SYSTEM")
    print("WITH IV SURFACE CALIBRATION")
    print("🔷"*35)
    
    # ========== SYNTHETIC MARKET DATA ==========
    print("\n1. GENERATING SYNTHETIC MARKET DATA...")
    
    S = 4700  # S&P 500 spot
    r = 0.05
    
    # Générer des données marché synthétiques
    strikes = np.array([4200, 4400, 4500, 4600, 4700, 4800, 4900, 5000, 5200])
    maturities_days = np.array([7, 14, 30, 60, 90])
    Ts = maturities_days / 365.0
    
    # Volatilité "réelle" avec smile et term structure
    def true_vol_surface(K, T):
        moneyness = K / S
        base = 0.18 + 0.10 * np.exp(-T * 3)  # Term structure
        smile = 0.05 * (1.0 / (moneyness + 1e-6)) ** 0.25  # Volatility smile
        return base + smile
    
    # Générer les prix de marché
    rows = []
    for T in Ts:
        for K in strikes:
            sigma = true_vol_surface(K, T)
            price = BlackScholesEngine.bs_price(S, K, T, r, sigma, option='call')
            rows.append({'K': float(K), 'T': float(T), 'price': float(price)})
    
    mkt_df = pd.DataFrame(rows)
    print(f"✓ Générés {len(mkt_df)} cotations marché")
    print(f"\nExemple de données marché:")
    print(mkt_df.head(10).to_string(index=False))
    
    # ========== CALIBRATION IV SURFACE ==========
    print("\n\n2. CALIBRATING IV SURFACE...")
    
    surface = IVSurfaceBuilder(mkt_df, S, r=r, option='call')
    print(f"✓ Surface IV calibrée")
    print(f"  Points bruts: {len(surface.sigs_raw)}")
    print(f"  Grille: {len(surface.grid_K)} x {len(surface.grid_T)}")
    
    # ========== SURFACE ANALYTICS ==========
    print("\n\n3. SURFACE ANALYTICS...")
    
    term_struct = surface.term_structure(S, [0.02, 0.05, 0.1, 0.25])
    print("\nTerm Structure (IV moyen par matérité):")
    for T, iv in term_struct.items():
        days = int(T * 365)
        print(f"  {days:3d}j: {iv*100:.2f}%")
    
    skew_30d = surface.volatility_skew(S, 30/365.0)
    print("\nVolatility Skew (30 jours, relative to ATM):")
    for K, iv in sorted(skew_30d.items()):
        print(f"  K={K:,.0f}: {iv*100:.2f}%")
    
    # ========== GENERATE POSITIONS ==========
    print("\n\n4. GENERATING TRADING POSITIONS...")
    
    portfolio = PortfolioManager(capital=100000)
    
    # Position 1: Short Volatility (30j)
    T_30 = 30 / 365.0
    K_atm = S
    iv_30 = surface.get_iv(K_atm, T_30)[0]
    greeks_call = BlackScholesEngine.bs_greeks(S, K_atm, T_30, r, iv_30, option='call')
    
    call_price = BlackScholesEngine.bs_price(S, K_atm, T_30, r, iv_30, option='call')
    
    portfolio.add_position({
        'instrument': 'S&P 500',
        'strategy': 'Short Volatility',
        'type': 'call',
        'side': 'short',
        'K': K_atm,
        'T': T_30,
        'qty': 1,
        'entry_price': call_price,
        'greeks': greeks_call
    })
    
    put_price = BlackScholesEngine.bs_price(S, K_atm, T_30, r, iv_30, option='put')
    greeks_put = BlackScholesEngine.bs_greeks(S, K_atm, T_30, r, iv_30, option='put')
    
    portfolio.add_position({
        'instrument': 'S&P 500',
        'strategy': 'Short Volatility',
        'type': 'put',
        'side': 'short',
        'K': K_atm,
        'T': T_30,
        'qty': 1,
        'entry_price': put_price,
        'greeks': greeks_put
    })
    
    # Position 2: Calendar Spread (NASDAQ)
    nasdaq_spot = 17500
    T_short = 30 / 365.0
    T_long = 90 / 365.0
    
    # Simuler des données NASDAQ
    nasdaq_rows = []
    for T in [T_short, T_long]:
        for K in [nasdaq_spot * 0.95, nasdaq_spot, nasdaq_spot * 1.05]:
            sigma_nasdaq = 0.20
            price = BlackScholesEngine.bs_price(nasdaq_spot, K, T, r, sigma_nasdaq, option='call')
            nasdaq_rows.append({'K': float(K), 'T': float(T), 'price': float(price)})
    
    nasdaq_df = pd.DataFrame(nasdaq_rows)
    nasdaq_surface = IVSurfaceBuilder(nasdaq_df, nasdaq_spot, r=r, option='call')
    
    iv_nasdaq_short = nasdaq_surface.get_iv(nasdaq_spot, T_short)[0]
    iv_nasdaq_long = nasdaq_surface.get_iv(nasdaq_spot, T_long)[0]
    
    greeks_short = BlackScholesEngine.bs_greeks(nasdaq_spot, nasdaq_spot, T_short, r, iv_nasdaq_short, option='call')
    greeks_long = BlackScholesEngine.bs_greeks(nasdaq_spot, nasdaq_spot, T_long, r, iv_nasdaq_long, option='call')
    
    portfolio.add_position({
        'instrument': 'NASDAQ 100',
        'strategy': 'Calendar Spread',
        'type': 'call',
        'side': 'short',
        'K': nasdaq_spot,
        'T': T_short,
        'qty': 1,
        'entry_price': BlackScholesEngine.bs_price(nasdaq_spot, nasdaq_spot, T_short, r, iv_nasdaq_short, option='call'),
        'greeks': greeks_short
    })
    
    portfolio.add_position({
        'instrument': 'NASDAQ 100',
        'strategy': 'Calendar Spread',
        'type': 'call',
        'side': 'long',
        'K': nasdaq_spot,
        'T': T_long,
        'qty': 1,
        'entry_price': BlackScholesEngine.bs_price(nasdaq_spot, nasdaq_spot, T_long, r, iv_nasdaq_long, option='call'),
        'greeks': greeks_long
    })
    
    portfolio.print_summary()
    
    # ========== PLOTTING ==========
    print("\n\n5. GENERATING VISUALIZATIONS...")
    fig1 = surface.plot_contours()
    fig2 = surface.plot_surface_3d()
    plt.show()
    
    print("\n✓ Système complet exécuté avec succès!")


if __name__ == "__main__":
    run_index_trading_demo()
