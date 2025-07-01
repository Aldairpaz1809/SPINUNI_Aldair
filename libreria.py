import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.interpolate import interp1d
import pandas as pd

# Definimos la energía libre como función de angulo (phi_M)
import numpy as np

import numpy as np

def energia_libre(angulos, parametros):
    # Obtenemos los parámetros
    Hu = parametros["Hu"]
    Hc = parametros["Hc"]
    M = parametros["M"]
    H = parametros["H"]

    Kc = Hc*2*M
    Ku = Hu*2*M
    # angulos
    phi_H = np.radians(parametros["phi_H"])
    phi_u = np.radians(parametros["phi_u"])
    phi_M,theta_M = angulos
    # dirección uniaxial
    e_u=np.array([np.cos(phi_u),np.sin(phi_u),0])
    # Componentes del vector de campo H
    H_vec = H * np.array([np.cos(phi_H), np.sin(phi_H), 0])

    # Componentes del vector de magnetización M
    alpha_1 = np.cos(phi_M)*np.sin(theta_M)
    alpha_2 = np.sin(phi_M)*np.sin(theta_M)
    alpha_3 = np.cos(theta_M)
    M_vec = M*np.array([alpha_1, alpha_2, alpha_3])

    # Cálculo de términos de energía libre
    # Término de Zeeman
    zeeman = -np.dot(H_vec, M_vec)
    
    # Término de anisotropía magnética cúbica
    ani_mag_cris = - Kc * (alpha_1**2 * alpha_2**2+alpha_2**2*alpha_3**2+alpha_3**2*alpha_1**2) # Término simplificado
     
    # Término de anisotropía uniaxial
    ani_uniaxial = -Ku* (np.dot(e_u, M_vec))**2/np.dot(M_vec,M_vec)
    # Término de forma (película delgada)

    forma  =  1/2*np.pi*M**2* alpha_3**2
    
    return zeeman + ani_mag_cris + ani_uniaxial + forma


def energias(angulos, parametros):
    # Obtenemos los parámetros
    Hu = parametros["Hu"]
    Hc = parametros["Hc"]
    M = parametros["M"]
    H = parametros["H"]

    Kc = Hc*2*M
    Ku = Hu*2*M
    # angulos
    phi_H = np.radians(parametros["phi_H"])
    phi_u = np.radians(parametros["phi_u"])
    phi_M,theta_M = angulos
    # dirección uniaxial
    e_u=np.array([np.cos(phi_u),np.sin(phi_u),0])
    # Componentes del vector de campo H
    H_vec = H * np.array([np.cos(phi_H), np.sin(phi_H), 0])

    # Componentes del vector de magnetización M
    alpha_1 = np.cos(phi_M)*np.sin(theta_M)
    alpha_2 = np.sin(phi_M)*np.sin(theta_M)
    alpha_3 = np.cos(theta_M)
    M_vec = M*np.array([alpha_1, alpha_2, alpha_3])

    # Cálculo de términos de energía libre
    # Término de Zeeman
    zeeman = -np.dot(H_vec, M_vec)
    
    # Término de anisotropía magnética cúbica
    ani_mag_cris = - Kc * (alpha_1**2 * alpha_2**2+alpha_2**2*alpha_3**2+alpha_3**2*alpha_1**2) # Término simplificado
     
    # Término de anisotropía uniaxial
    ani_uniaxial = -Ku * (np.dot(e_u, M_vec))**2/np.dot(M_vec,M_vec)
    # Término de forma (película delgada)

    forma  =  1/2*np.pi*M**2* alpha_3**2
    return zeeman, ani_mag_cris, ani_uniaxial, forma     



def AMR_simu(phi_M, theta_M, phi_J, r_t, r_p, p_ahe):
    R = np.zeros((len(theta_M), 3))
    i = np.array([np.cos(phi_J), np.sin(phi_J), 0])
    for idx, (alpha, beta) in enumerate(zip(phi_M, theta_M)):
        m = np.array([
            np.cos(alpha) * np.sin(beta),
            np.sin(alpha) * np.sin(beta),
            np.cos(beta)
        ])
        ohm = r_t * i
        amr = (r_p - r_t) * np.dot(i, m) * m
        ahe = p_ahe * np.multiply(i, m)        
        R[idx] = ohm + amr + ahe
        
    return R

def angulo(parametros,paso=1e-2):
    H = parametros["H"]
    H_vals = H * np.concatenate((np.arange(-1, 1, paso), np.arange(1, -1,-paso)))
    
    phi_M_vals = [np.radians(45)]  # Valor inicial para phi_M
    theta_M_vals = [np.radians(45)] # Valor inicial para theta_M
    for h in H_vals:
        parametros["H"] = h
        res = minimize(energia_libre, x0=[phi_M_vals[-1],theta_M_vals[-1]], args=(parametros,))
        phi_M_vals.append(res.x[0])
        theta_M_vals.append(res.x[1])        
    phi_M_vals.pop(0)
    theta_M_vals.pop(0)
    return np.array(phi_M_vals, float),np.array(theta_M_vals),H_vals

def is_numeric(value):
    return pd.to_numeric(value, errors='coerce')

def leer_archivo(path):
    df = pd.read_csv(path, encoding="latin-1")
    df.columns = ['Rxx (ohm)', 'Rxy (ohm)', 'EM Current (percentage)', 'Vxx (mV)',
                  'Vxy (mV)', 'Magnetic Field (T)', 'Time stamp', 'T sample (K)',
                  'T valve (k)', 'DC current (mA)', 'angle (°)']

    # Convertir a numérico y eliminar filas no numéricas
    df_numeric = df.map(is_numeric)
    df_cleaned = df_numeric.dropna()
    return df_cleaned


def angulo2(parametros,paso=1e-3):
    H = parametros["H"]
    #H_vals = H * np.concatenate((np.arange(-1, 1, paso), np.arange(1, -1,-paso))) 
    phi_M_vals = [np.radians(parametros["phi_H"])]  # Valor inicial para phi_M
    res = minimize(energia_libre, x0=[phi_M_vals[-1]], args=(parametros,))
    phi_M_vals.append(res.x[0])        
    phi_M_vals.pop(0)
    return np.array(phi_M_vals, float)


def analizar_histeresis(x, y):
    """
    Esta función obtiene el campo coercitivo (Hc),
    el campo de saturación (Hs) y la magnetización remanente (Mr)
    de medio loop de una curva de histéresis.
    """
    x=np.array(x)
    y=np.array(y)
    H_c=0
    H_s=0
    Mr=0
    Ms=0
    error=1
    do=True
    i=0
    while do:
        if y[i]==0:
            H_c=x[i]
            do=False
        if y[i]*y[i+1]<0:
            H_c=x[i]
            do=False
        i=i+1
    do=True
    i=0
    while do:
        if y[i]>0:
            error=abs((y[i+1]-y[i])/y[i])
        if error<=0.01:
            H_s=x[i]
            Ms=y[i]
            do=False
        i=i+1 
    do=True
    i=0
    while do:
        if x[i]==0:
            Mr=y[i]
            do=False
        if x[i]*x[i+1]<0:
            Mr=y[i]
            do=False
        i=i+1
    return H_c,H_s,Mr,Ms