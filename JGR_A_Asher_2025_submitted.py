#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May  2 15:04:31 2024

@author: asher
"""


#tracking the H2O plume with FPH sondes...
import os
import glob
import csv
import pandas as pd
import netCDF4 as nc
import numpy as np
import math
import seaborn
from matplotlib import pyplot as plt
import matplotlib.ticker as tck
from matplotlib.ticker import MultipleLocator
import matplotlib.tri as tri
from scipy.interpolate import griddata
from scipy import signal
from scipy import interpolate
from scipy import stats
import matplotlib.dates as mdates
import datetime as dt
from datetime import datetime
from datetime import timedelta
from datetime import date
import PyMieScatt

#from cartopy import config
#import cartopy.crs as crs
from matplotlib import colorbar, colors

def YrM2DS(Year, Month):
    DateString = str(Year) + '-' + str(Month) + '-15'
    return DateString



def getMonth(Launch):
    Month = int(Launch[5:7])
    Year = int(Launch[0:4])
    YrMon = str(Year) + '-' + str(Month)
    return Month, Year

def DT2D(DateTimeString):
    Date = DateTimeString[0:10]
    dateTime = dt.datetime.strptime(Date, '%Y-%m-%d').toordinal()
    DOY_since2022 = dateTime - 738156 #days since Jan. 1 2022
    return Date, DOY_since2022

def conv_fract_year_DSHT(fractyear):

    year = int(fractyear)
    d = timedelta(days=(fractyear - year)*365) #does not take into account leap years
    day_one = datetime(year,1,1)
    date = d + day_one
    datestr = str(year) + '-01-01'
    dateTime = dt.datetime.strptime(datestr, '%Y-%m-%d').toordinal()
    DSHT = dateTime + (fractyear - year)*365 - 738156
    return DSHT

# calculate days since Jan. 1 2022 from year for GloSSAC data
def calculate_days_since_ht(year_value):
        reference_date = pd.to_datetime('2022-01-01 00:00:00')
        
        integer_year = int(year_value)
        
        # Check for leap year to determine days in the year
        is_leap = (integer_year % 4 == 0 and integer_year % 100 != 0) or (integer_year % 400 == 0)
        days_in_year = 366 if is_leap else 365
        
        # Calculate fractional days
        fractional_days = (year_value - integer_year) * days_in_year
        
        # Create datetime object from the year and fractional days
        converted_datetime = pd.to_datetime(f'{integer_year}-01-01 00:00:00') + pd.to_timedelta(fractional_days, unit='d')
        
        # Calculate the difference in days
        time_delta = converted_datetime - reference_date
        
        return time_delta.days
    
def WSWD2UV(ws, wdir):
    #define some constants
    DperR = 180/np.pi
    RperD = np.pi/180
    
    U= -ws * np.cos(wdir*RperD)
    V= -ws * np.sin(wdir*RperD)
    
    return U,V


def UV2WSWD(U,V):
    #define some constants
    DperR = 180/np.pi
    RperD = np.pi/180
    
    ws = np.sqrt(U**2 + V**2)
    wdir = np.arctan2(-V,-U) * DperR
    
    return ws,wdir


def  StratTrop_aircore(PotT): #two additional possible arguments Altitude, Tropopause

    if ((PotT >= 380) & (PotT <= 450)):
         AtmosLayer = 'Lower Stratosphere'
    elif ((PotT > 450) & (PotT <= 550)):
        AtmosLayer = 'Lower Middle Stratosphere'
    elif ((PotT > 550) & (PotT <= 800)):
        AtmosLayer = 'Middle Stratosphere'
    elif (PotT > 800):
        AtmosLayer = 'Upper Stratosphere'
    else:
        AtmosLayer = 'Troposphere' #maybe should group lowermost strat with lower stratosphere (as discussed in Figure 1)...
    return AtmosLayer


def PwLookuptable(T1, Pwa):
    #Lookup table for H2SO4 aerosol %wt given partial pressure of H2O and T (K) 
    #Tabazadeh et al., 1997 GRL vol. 24 (15)
    
    Pw = np.round_(Pwa, decimals = 5)
    #print('Lookup table Pw : ' + str(Pw))
    
    T = T1 + 273.15 #can interpolate between table values..
    #Pwa must be in hPa/mb
    Wi = np.linspace(0.1, 0.8, 15) #Tabazadeh et al., 1997 GRL vol. 24 (15) Table 1.
    W_0 = np.linspace(0.1, 0.8, 701) #71 to the 10's place (or nearest % of % wt)
    ai = [19.726, 19.747, 19.761, 19.794, 19.883, 20.078, 20.379, 20.637, 20.682, 20.55, 20.405, 20.383, 20.585, 21.169, 21.808 ]
    bi = [-4364.8, -4390.9, -4414.7,  -4451.1, -4519.2, -4644.0, -4828.5, -5011.5, -5121.3, -5177.6, -5252.1, -5422.4, -5743.8, -6310.6, -6985.9 ]
    ci = [-147620, -144690, -142940, -140870, -136500, -127240, -112550, -98811, -94033, -96984, -100840, -97966, -83701, -48396, -12170]
    a = pd.Series(np.interp(W_0, Wi, ai))
    b = pd.Series(np.interp(W_0, Wi, bi))
    c = pd.Series(np.interp(W_0, Wi, ci))
    W_1 = pd.Series(W_0)
    
    PwTable = pd.DataFrame({'a': a, 'b': b, 'c': c, 'W_1': W_1})#(a, b, c, W_1)
    PwTable['T'] = T
    
    PwTinit = pd.DataFrame({'a': ai, 'b': bi, 'c': ci, 'W': Wi})
    PwTinit['T'] = T
    
    PwTinit['Pw'] = PwTinit.apply(lambda x: PwCalc(x['a'], x['b'], x['c'], x['T']), axis=1)
    PwTable['Pw_calc'] = PwTable.apply(lambda x: PwCalc(x['a'], x['b'], x['c'], x['T']), axis=1)
    #create dictionary and look up H2SO4 weight fraction (apply to mass)
    PwTable.drop(['a', 'b', 'c', 'T'], axis = 1, inplace=True)
    PwDict = pd.Series(PwTable.Pw_calc.values,index=PwTable.W_1).to_dict()
    #find the closest dictionary look-up value
    W_T, Pw_t = min(PwDict.items(), key=lambda x: abs(Pw - x[1]))
    W = W_T
    
    #if the wt% is greater than or equal to 0.8, use the Gmitro and Vermeulen  1964 parameterization eq. 16; partial molar properties are listed in Table 3.
    if W_T >= 0.8:
        W_GV = pd.Series([0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98]) #maybe go up to 0.98 W?
        R = 1.98726
        Cp_298 = pd.Series([9.77, 10.36, 13.78, 18.96, 22.13, 22.76, 22.30, 21.48, 20.44, 19.32, 18.06, 16.64, 15.05, 13.25])
        L_298 = pd.Series([-3475, -4015, -4656, -5319, -5938, -6419, -6627, -6816, -6983, -7139, -7286, -7433, -7574, -7712])
        F_F0 = pd.Series([-3090, -3427, -3789, -4167, -4557, -4960, -5165, -5375, -5595, -5830, -6090, -6390, -6741, -7204])
        alpha = pd.Series([0.0114, 0.0568, 0.1233, 0.0666, -0.0120, -0.0346, -0.0398, -0.0427, -0.0436, -0.0428, -0.0405, -0.0368, -0.0314, -0.024])
        
        A1 = -3.67340
        B1 = -4143.5
        C1 =  10.24353
        D1 = 0.618943E-3
        E = 0
        #calculate the constants based on constants above and Temperature   
        A = A1 + 1/R * (Cp_298 - 298.15 * alpha)
        B = B1 + 1/R * (L_298 - 298.15 * Cp_298 + 298.15**2/2 * alpha)
        C = C1 + 1/R * (Cp_298 + (F_F0 - L_298) * 1/298.15)
        D = D1 - alpha/(2 * R)
        #calculate Pw
        
        PwTable_GV = pd.DataFrame({'A': A, 'B': B, 'C': C, 'D': D, 'E': E, 'W': W_GV})#
        PwTable_GV['T'] = T
        
        PwTable_GV['pH2O'] = PwTable_GV.apply(lambda x: PwCalc_GV1964(x['A'], x['B'], x['C'], x['D'], x['E'], x['T']), axis = 1)                          
        
        PwTable_GV.drop(['A', 'B', 'C', 'D', 'E', 'T'], axis = 1, inplace=True)
        PwDict_GV = pd.Series(PwTable_GV.pH2O.values,index=PwTable_GV.W).to_dict()
        W_GV, Pw_t = min(PwDict_GV.items(), key=lambda x: abs(Pw - x[1]))
        W = W_GV

    return W

def PwCalc(a, b, c, T):
    #use polynomial to calc. eq. partial pressure of H2O given T
    #Tabazadeh et al., 1997 GRL vol. 24 (15) Table 1. eq
        Pw_0 = math.exp(a + b/T + c/(T**2))
        Pw = np.round_(Pw_0, decimals = 5)
        return Pw

    
def PwCalc_GV1964(A,B,C,D,E,T):
    #Gmitro and Vermeulen 1964 AIChE Journal vol. 10 (5) pg. 740 746 eq. 16
        Pwlog = A * np.log(298.15/T) + B/T + C + D*T + E * np.power(T,2)
        Pw = np.exp(Pwlog) #units of partial pressure in atmospheres
        Pwa = Pw * 1013.25#conversion factor from atmospheres to mb
        return Pwa
    
    
def LSTheta(PotT, Altitude, Tropopause): #two additional possible arguments Altitude, Tropopause
#read in tropopause from FLE2 files
#calculate WMO tropopause from CFH files
#Use Tropopause to 380 as lowermost stratosphere...
    #if ((PotT <= 400) & (Altitude > Tropopause)):
    if ((PotT > 390) & (PotT <= 420)):
        AtmosLayer = '380 - 410 K'
    #elif (PotT > 800):
    #elif (PotT > 800):
    #    AtmosLayer = 'Upper Stratosphere'
    else:
        AtmosLayer = 'Other' #maybe should group lowermost strat with lower stratosphere (as discussed in Figure 1)...
        
    return AtmosLayer 

def StratTrop(PotT, Altitude, Tropopause): #two additional possible arguments Altitude, Tropopause
#read in tropopause from FLE2 files
#calculate WMO tropopause from CFH files
#Use Tropopause to 380 as lowermost stratosphere...
    if ((PotT > 380) & (PotT <= 450)):
         AtmosLayer = 'Lower Stratosphere'
    elif ((PotT > 450) & (PotT <= 550)):
        AtmosLayer = 'Lower Middle Stratosphere'
    elif ((PotT > 550) & (PotT <= 800)):
        AtmosLayer = 'Middle Stratosphere'
    elif ((PotT <= 380) & (Altitude > Tropopause)):
        AtmosLayer = 'Lowermost Stratosphere'
    #elif (PotT > 800):
    #    AtmosLayer = 'Upper Stratosphere'
    else:
        AtmosLayer = 'Other' #maybe should group lowermost strat with lower stratosphere (as discussed in Figure 1)...
        
    if (PotT > 380): #change this to tropopasue once you know it...
        StratTotal = 'Stratosphere'
    else:
        StratTotal = 'Troposphere'
    
    #calculate dales equivilent altitude range...
    if ((Altitude > 24) & (Altitude <= 28)):
        AltBand = '24-28km'
    elif ((Altitude > 20) & (Altitude <= 24)):
        AltBand = '20-24km'
    elif ((Altitude > 16) & (Altitude <= 20)):
        AltBand = '16-20km'
    else:
        AltBand = 'Other' #maybe should group lowermost strat with lower stratosphere (as discussed in Figure 1)...

        
    return AtmosLayer, StratTotal, AltBand






def defHem(Location): #two additional possible arguments Altitude, Tropopause
#read in tropopause from FLE2 files
#calculate WMO tropopause from CFH files
#Use Tropopause to 380 as lowermost stratosphere...
    if (Location == 'Reunion'):
        Hemisphere = 'SH'
    elif (Location == 'Lauder'):
            Hemisphere = 'SH'
    elif (Location == 'Antarctica'):
            Hemisphere = 'SH'
    else:
        Hemisphere = 'NH'#maybe should group lowermost strat with lower stratosphere (as discussed in Figure 1)...
    return Hemisphere 

def conDS2DT(Launch, Measurement):
    if Measurement == 'MLS':
        dateTime = dt.datetime.strptime(Launch, '%Y-%m-%d')
    elif Measurement == 'SAGE':
        dateTime = dt.datetime.strptime(Launch, '%Y-%m-%d')
    elif Measurement == 'Aerosol':
        dateTime = dt.datetime.strptime(Launch, '%Y-%m-%d')
    else:
        dateTime = dt.datetime.strptime(Launch, '%Y/%m/%d')
    return dateTime

def D2D(DateTimeString):
    Date = DateTimeString[0:10]
    dateTime = dt.datetime.strptime(Date, '%Y-%m-%d').toordinal()
    DOY_since2022 = dateTime - 738156 #days since HTHH eruption (Jan. 15)
    return DOY_since2022

def calcTheta(T, P):
    T_K = T + 273.15
    k = 0.286
    P0 = 1000 #hPa or mb reference pressure
    Theta = T_K * ((P0/P)**k)
    return Theta

def conDS2D(Launch, Measurement):
    if Measurement == 'MLS':
        dateTime = dt.datetime.strptime(Launch, '%Y-%m-%d').toordinal()
    elif Measurement == 'SAGE':
        dateTime = dt.datetime.strptime(Launch, '%Y-%m-%d').toordinal()
    elif Measurement == 'Aerosol':
        dateTime = dt.datetime.strptime(Launch, '%Y-%m-%d').toordinal()
    else:
        dateTime = dt.datetime.strptime(Launch, '%Y/%m/%d').toordinal()
    DOY_since2022 = dateTime -738156 #days since Jan. 1 2022

    return DOY_since2022

def Loc2Lat(Location):
    if Location == 'Utqiagvik':
        Lat = 71.3
    elif Location == 'Barrow':
            Lat = 71.3
    elif Location == 'Boulder':
        Lat = 40.0 #boulder
    elif Location == 'Lijiang':
        Lat = 26.85
    elif Location == 'Hilo':
        Lat =  20.0
    elif Location == 'SanJose':
        Lat = 9.94
    elif Location == 'Reunion':
        Lat = -21.0
    elif Location == 'Lauder':
        Lat = -45.0
    elif Location == 'ScottBase':
        Lat = -77.85
    else :
        Lat = np.NaN
    return Lat

def Loc2PartRad(Location):
    if Location == 'Utqiagvik':
        rad = 100 #nm
    elif Location == 'Barrow':
        rad = 100
    elif Location == 'Boulder':
        rad = 100 #boulder
    elif Location == 'Lijiang':
        rad = np.NaN
    elif Location == 'Hilo':
        rad = 125
    elif Location == 'SanJose':
        rad = np.NaN
    elif Location == 'Reunion':
        rad = 350
    elif Location == 'Lauder':
        rad = 375
    elif Location == 'ScottBase':
        rad = 150
    else :
        rad = np.NaN
    density = 1.7
    return rad, density

#calculate aerosol mass mixing ratios and mass column

def H2O_massCalc(Press, AirTemp, H2O_ppmv):
    #constants
    
    R = 83.1446261815324 # L hPa K-1 mol -1
    #PV = nRT; V/ N  = R Tamb/ Pamb
    M = 7.25E18 #molecules 
    Avo = 6.022E23
    AirTemp_K = AirTemp + 273.15
    convFac = 1E6 #g to ug convert mass of aerosols
     #Pressure hPa or mb
    VertRes = 100 #(m) vertical resolution
    MW_H2O = 18.02
    conv_factor = 1E3 #cm-3 in m-3; also g to Mg
    
    #ppmv is parts per million volume water in air
   # H2O_mass = H2O_ppmv * M * Press / AirTemp_K / Avo * MW_H2O * conv_factor *VertRes #g m-2
    
    #H2O_mass = H2O_ppmv * Press / AirTemp_K / R * conv_factor *VertRes * MW_H2O / conv_factor #Mg m-2
    
    H2O_mmr = H2O_ppmv #* 18.01528/28.9667 #1000 converts g-1 to kg-1; units in mg/, *1000 for ug kg-1
    #H2O_mmr = H2O_ppmv 
    return H2O_mmr #ug kg-1

#calculate aerosol mass mixing ratios and mass column
def H2SO4_massCalc(Press, AirTemp, volume):

    
    #constants
    AirTemp_K = AirTemp + 273.15 #air temp in K
    Rgas = 287.058 #J K-1 kg-1 or Pa m3 K-1 kg-1
    R_unv = 8.3144 #m3 Pa K-1 mol -1
    convFac = 1E6 #g to ug convert mass of aerosols
    Pressure = Press * 100  #convert Pressure hPa to Pa

    perwt_pops = 0.7 #actually calculate this number based on available data! H2O and T needed. Then need POPS internal temperature to calculate density at the time of measurement
    Density = 1.83 #approximate dry mass of aerosol
    
    #[Density, Density_calc_unc]=  DensityCalc(perwt_pops, LFEtempC)
    
    #Mass = volume * 1e-21 * Density  ## Converts nm3 to cm3 and multiplies by density
    #Mass_ugpkgSTP = Mass / Pressure * Rgas * AirTemp_K * 1E6 * convFac
    
    Mass = volume * Density * 1E6 * 1E-12 #convert um3 -> cm3 (aerosol volume)   cm3 -> m3  (air volume); 1.8 g cm3 density of sulfate aerosol. final units g H2SO4 / ambient m3 air 
    Mass_ugpkgSTP = Mass / Pressure * Rgas * AirTemp_K * 1E6 #g m-3 Pa-1 * K * Pa  m3 K-1 kg -1 *ug kg-1 aerosol in air

    return Mass_ugpkgSTP


def getPOPSdf(vertBins):
    #read in POPS data
    os.chdir('/Users/asher/Documents/CurrentDocs/Add_NZ_POPS/')
    filelist = glob.glob('*.csv')
    #path = '/Users/easher/Desktop/Tonga/Submission/POPSDataForPublication/Finalized'
    df = pd.DataFrame()
    for file in filelist:
        print(file)
        
                
        if (file == 'la223_20240321.csv'):
                colNames = ['GMTdateYmD', 'GMTtime'	, 'milliseconds', 'GMTSSM', 'elapsedMin', 
            'AltitudeIMETkm','frostADC','filteredFrostADC', 'sunlightADC', 'lowSunADC',
            'MirorheatPWM', 'FrostPtTempC','AvgFrostPtTempAVRcalc','H2OmrPPMV', 
            'opticsTempC',	 'opticsHeatADC', 'PressureHygrMB', 'PressSensorTempC', 
            'AltitudeCalchygrometerPressKm',	 'hygrometerBatV',
            'TotColH2Ohygrmm','hygrometerRH',	 'iMetPressMB', 'iMetTempCorrC',
            'iMetAirTempCraw', 'iMetRH%', 'iMetFrostPtC','iMetinternalTempC',
            'iMetBatV', 'iMetThetaK','iMetPressSensorTempC', 'iMetRHsensorTempC',
            'iMetASCENTms', 'iMetWVPPMV','iMetTotColH2Omm', 'O3mPa', 'O3ppmv',	 'TotColO3DU', 
            'TotColO3DUextrap', 'O3currentUA', 'O3pumpTempC', 'O3pumpIMA', 'O3BatV',
            'GPSlat', 'GPSlon', 'GPSaltkm',	 'GPSsat', 'GPSpressMB', 'GPSwsms',
            'GPSwdDeg',	 'GPSASCENTms',	 'GPSxeastVelms', 'GPSxNorthvelms', 'GPSupvelms',
            'GPSTimeGMT', 'GPSHeadDeg','GPSelevAngleDeg', 'GPSDistkm',	 'predictedlandlat',
            'predictedlandlon',	 'predtimetolandmin','MirrorNum','Cal0degC','Caln45degC',
            'Caln79degC', 'POPSflowCCpS', 'POPStempC','POPSdataStatus', 'POPSbaseline', 'POPSmaxStdDev', 'POPSbaselineStdDev',
            'POPSavgWdithUS',  'POPS Particle Conc [pps]',	 'POPS Pressure [hPa]',	 'POPS Pump FB',	 'POPS Laser Temp [deg C]',	 'POPS Laser FB',	 'POPS LD Monitor',	 'POPS Batt Voltage [V]', 'POPSlastAltitude',
            'B1', 'B2', 'B3', 'B4', 'B5',	'B6', 'B7',	'B8',	'B9','B10',
            'B11', 'B12', 'B13', 'B14','B15']
                head = 27
    
        else:
                colNames = ['GMTdateYmD', 'GMTtime'	, 'milliseconds', 'GMTSSM', 'elapsedMin', 
            'AltitudeIMETkm','frostADC','filteredFrostADC', 'sunlightADC', 'lowSunADC',
            'MirorheatPWM', 'FrostPtTempC','AvgFrostPtTempAVRcalc','H2OmrPPMV', 
            'opticsTempC',	 'opticsHeatADC', 'PressureHygrMB', 'PressSensorTempC', 
            'AltitudeCalchygrometerPressKm',	 'hygrometerBatV',
            'TotColH2Ohygrmm','hygrometerRH',	 'iMetPressMB', 'iMetTempCorrC',
            'iMetAirTempCraw', 'iMetRH%', 'iMetFrostPtC','iMetinternalTempC',
            'iMetBatV', 'iMetThetaK','iMetPressSensorTempC', 'iMetRHsensorTempC',
            'iMetASCENTms', 'iMetWVPPMV','iMetTotColH2Omm', 'O3mPa', 'O3ppmv',	 'TotColO3DU', 
            'TotColO3DUextrap', 'O3currentUA', 'O3pumpTempC', 'O3pumpIMA', 'O3BatV',
            'GPSlat', 'GPSlon', 'GPSaltkm',	 'GPSsat', 'GPSpressMB', 'GPSwsms',
            'GPSwdDeg',	 'GPSASCENTms',	 'GPSxeastVelms', 'GPSxNorthvelms', 'GPSupvelms',
            'GPSTimeGMT', 'GPSHeadDeg','GPSelevAngleDeg', 'GPSDistkm',	 'predictedlandlat',
            'predictedlandlon',	 'predtimetolandmin','MirrorNum','Cal0degC','Caln45degC',
            'Caln79degC','POPSflowCCpS', 'POPStempC','POPSdataStatus', 'POPSbaseline', 'POPSmaxStdDev', 'POPSbaselineStdDev',
                    'POPSavgWdithUS',  'POPS Particle Conc [pps]',	 'POPS Pressure [hPa]',	 'POPS Pump FB',	 'POPS Laser Temp [deg C]',	 'POPS Laser FB',	 'POPS LD Monitor',	 'POPS Batt Voltage [V]','POPSlastAltitude', 'B1', 'B2', 'B3', 'B4',
                    'B5',	'B6', 'B7',	'B8','B9','B10', 'B11', 'B12', 'B13', 'B14','B15', 'B16', 'B17', 'B18', 'B19', 'B20', 'B21', 'B22', 'B23', 'B24', 'B25', 'B26', 'B27', 'B28', 'B29', 'B30', 'B31', 'B32', 'B33', 'B34', 'B35', 'B36']
                head = 27
            
            
        df1= pd.read_csv(file, delimiter = ',', header=head, names = colNames, dtype=None, low_memory=False)
        df1.head()

        if (file == 'la223_20240321.csv'):    #this will need to change if pulling all the csv files for these calculations...
            df1['B16'] = -99999
            df1['B17'] = -99999 
            df1['B18'] = -99999
            df1['B19'] = -99999
            df1['B20'] = -99999
            df1['B21'] = -99999
            df1['B22'] = -99999 
            df1['B23'] = -99999
            df1['B24'] = -99999
            df1['B25'] = -99999
            df1['B26'] = -99999
            df1['B27'] = -99999 
            df1['B28'] = -99999
            df1['B29'] = -99999
            df1['B30'] = -99999
            df1['B31'] = -99999
            df1['B32'] = -99999 
            df1['B33'] = -99999
            df1['B34'] = -99999
            df1['B35'] = -99999
            df1['B36'] = -99999
        #df1['GPSwdRad'] = np.deg2rad(270-df1['GPSwdDeg'])
        #df1['U'] = df1['GPSwsms']*np.cos(df1['GPSwdRad'])
        #df1['V'] = df1['GPSwsms']*np.sin(df1['GPSwdRad'])
        
        
        df1["GMTdateYmD"]= df1["GMTdateYmD"].str.replace("3/21/24", "2024/03/21", case = False) 
        df1["GMTdateYmD"]= df1["GMTdateYmD"].str.replace("9/13/24", "2024/09/13", case = False) 
        df1["GMTdateYmD"]= df1["GMTdateYmD"].str.replace("11/5/24", "2024/11/05", case = False) 
        df1["GMTdateYmD"]= df1["GMTdateYmD"].str.replace("2/5/25", "2025/02/05", case = False)
        
        df1['LaunchNo'] = (file[0:5])
        
        #Filter POPS data based on various conditions...
        df1 = df1[df1.POPSflowCCpS >= 3.0]
        df1[df1 == 99999] = np.NAN
        df1[df1 == -99999] = np.NAN
        #could create a function to do this cleaning...            
        df1['POPSflowCCpS'] = pd.to_numeric(df1['POPSflowCCpS'], errors='coerce').fillna(0)    
        #flow corrected for differences in POPS temperature and outside air temperature (in Kelvin)
        df1['POPSTempCorrection'] = (df1['iMetTempCorrC']+273.15)/(df1['POPStempC']+273.15)
        df1['POPSflowCorrCCpS'] = df1['POPSflowCCpS']*df1['POPSTempCorrection']
        #df1['ratioWidth2Flow'] = df1['POPSavgWdithUS']/df1['POPSflowCCpS']
        #df = df.append(df1)
        df = pd.concat([df, df1],  ignore_index=True, sort=False) 
        del df1
        


    
    #create binned altitude and Flight (ascent/descent) for merge
    df['Flight'] = df['iMetASCENTms'].apply(lambda x: 'Ascent' if x > 0 else 'Descent')
    df = df[df['Flight'] == 'Ascent'] #only ascent data
    
    #need Air temperature in Kelvin
    df['Air Temp (K)'] = df['iMetTempCorrC']+ 273.15
    
    #calculate basic number concentration(s) (#/ cm-3) and surface area
    df[['B1', 'B2','B3','B4', 'B5', 'B6', 'B7','B8', 'B9', 'B10', 'B11', 'B12', 'B13', 'B14','B15', 'B16', 'B17', 'B18', 'B19', 'B20', 'B22', 'B23', 'B24', 'B25', 'B26', 'B27', 'B28', 'B29', 'B30', 'B31', 'B32', 'B33', 'B34', 'B35', 'B36']]\
    = df[['B1', 'B2','B3','B4', 'B5', 'B6', 'B7','B8', 'B9', 'B10', 'B11', 'B12', 'B13','B14','B15', 'B16', 'B17', 'B18', 'B19', 'B20', 'B22', 'B23', 'B24', 'B25', 'B26', 'B27', 'B28', 'B29', 'B30', 'B31', 'B32', 'B33', 'B34', 'B35', 'B36']].div(df['POPSflowCorrCCpS'].values,axis=0)
    
    
    
    
    #2024-03-21 has 15 bins but 2024-09-13 and 2024-11-05 have 36 bins
    df['Composition'] = df.apply(lambda x: Plume(x['LaunchNo'], x['Flight'], x['GPSaltkm']), axis=1)
    df['Aer_Conc'] =  df[['B1', 'B2','B3','B4', 'B5', 'B6', 'B7','B8', 'B9', 'B10', 'B11', 'B12', 'B13','B14','B15', 'B16', 'B17', 'B18', 'B19', 'B20', 'B22', 'B23', 'B24', 'B25', 'B26', 'B27', 'B28', 'B29', 'B30', 'B31', 'B32', 'B33', 'B34', 'B35', 'B36']].sum(axis=1)
    df[['Surface Area  (#µm^2 cm^{-3})', 'Volume  (#µm^3 cm^{-3})']] = df.apply(lambda x: pd.Series( CalcSurfArea (x['Composition'], x['B1'], x['B2'], x['B3'], x['B4'], x['B5'], x['B6'], x['B7'], x['B8'], x['B9'], x['B10'], x['B11'], x['B12'], x['B13'], x['B14'], x['B15'],
        x['B16'], x['B17'], x['B18'], x['B19'], x['B20'], x['B21'], x['B22'], x['B23'], x['B24'], x['B25'], x['B26'], x['B27'], x['B28'], x['B29'], x['B30'], x['B31'], x['B32'], x['B33'], x['B34'], x['B35'],x['B36'])), axis=1)
   # df[['Date', 'DaysSinceHT']] = df1.apply(lambda x: pd.Series(DT2D(x['DateTime(yyyy-mm-dd HH:MM:SS)'])),  axis=1)
    df['Effective Radius (nm)'] = df.apply(lambda x: eRadCalc(x['Composition'], x['B1'], x['B2'], x['B3'], x['B4'], x['B5'], x['B6'], x['B7'], x['B8'], x['B9'], x['B10'], x['B11'], x['B12'], x['B13'], x['B14'], x['B15'], x['B16'], x['B17'],
                                                              x['B18'], x['B19'], x['B20'], x['B21'], x['B22'], x['B23'], x['B24'], x['B25'], x['B26'], x['B27'], x['B28'], x['B29'], x['B30'], x['B31'], x['B32'], x['B33'], x['B34'], x['B35'],x['B36']), axis=1)
    
    #calculate percent weight and density - will need tio do this for all files
    #new_df['H2SO4_%wt_pops'] = new_df.apply(lambda x: PwLookuptable(x['POPStempC'], x['Pw_frostpoint']), axis = 1)
    
    df['Altitude (km)'] = pd.cut(df['GPSaltkm'], bins=vertBins,labels = AltLabels, include_lowest=True) 
    df['Altitude (km)'] = pd.to_numeric(df['Altitude (km)'], errors='coerce').fillna(0) 
    df1= df.groupby(['GMTdateYmD','LaunchNo', 'Altitude (km)', 'Flight'],as_index=False).mean(numeric_only=True) 
    df1.rename({"GMTdateYmD": "Date"}, inplace=True)
    df1['Measurement'] = 'Aerosol'
    df1['Location'] = 'Lauder'
    df1['DateTime'] = np.NaN
    df1['Launch_Latitude'] = np.NaN
    df1['Extinction WV532 (km-1)'] = np.NaN
    df1['DaysSinceHT'] = df1.apply(lambda x: conDS2D(x['GMTdateYmD'], x['Measurement']), axis=1)
    
    return df1


def PwLookuptable(T1, Pwa):
    #Lookup table for H2SO4 aerosol %wt given partial pressure of H2O and T (K) 
    #Tabazadeh et al., 1997 GRL vol. 24 (15)
    
    Pw = np.round_(Pwa, decimals = 5)
    #print('Lookup table Pw : ' + str(Pw))
    
    T = T1 + 273.15 #can interpolate between table values..
    #Pwa must be in hPa/mb
    Wi = np.linspace(0.1, 0.8, 15) #Tabazadeh et al., 1997 GRL vol. 24 (15) Table 1.
    W_0 = np.linspace(0.1, 0.8, 701) #71 to the 10's place (or nearest % of % wt)
    ai = [19.726, 19.747, 19.761, 19.794, 19.883, 20.078, 20.379, 20.637, 20.682, 20.55, 20.405, 20.383, 20.585, 21.169, 21.808 ]
    bi = [-4364.8, -4390.9, -4414.7,  -4451.1, -4519.2, -4644.0, -4828.5, -5011.5, -5121.3, -5177.6, -5252.1, -5422.4, -5743.8, -6310.6, -6985.9 ]
    ci = [-147620, -144690, -142940, -140870, -136500, -127240, -112550, -98811, -94033, -96984, -100840, -97966, -83701, -48396, -12170]
    a = pd.Series(np.interp(W_0, Wi, ai))
    b = pd.Series(np.interp(W_0, Wi, bi))
    c = pd.Series(np.interp(W_0, Wi, ci))
    W_1 = pd.Series(W_0)
    
    PwTable = pd.DataFrame({'a': a, 'b': b, 'c': c, 'W_1': W_1})#(a, b, c, W_1)
    PwTable['T'] = T
    
    PwTinit = pd.DataFrame({'a': ai, 'b': bi, 'c': ci, 'W': Wi})
    PwTinit['T'] = T
    
    PwTinit['Pw'] = PwTinit.apply(lambda x: PwCalc(x['a'], x['b'], x['c'], x['T']), axis=1)
    PwTable['Pw_calc'] = PwTable.apply(lambda x: PwCalc(x['a'], x['b'], x['c'], x['T']), axis=1)
    #create dictionary and look up H2SO4 weight fraction (apply to mass)
    PwTable.drop(['a', 'b', 'c', 'T'], axis = 1, inplace=True)
    PwDict = pd.Series(PwTable.Pw_calc.values,index=PwTable.W_1).to_dict()
    #find the closest dictionary look-up value
    W_T, Pw_t = min(PwDict.items(), key=lambda x: abs(Pw - x[1]))
    W = W_T
    
    #if the wt% is greater than or equal to 0.8, use the Gmitro and Vermeulen  1964 parameterization eq. 16; partial molar properties are listed in Table 3.
    if W_T >= 0.8:
        W_GV = pd.Series([0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98]) #maybe go up to 0.98 W?
        R = 1.98726
        Cp_298 = pd.Series([9.77, 10.36, 13.78, 18.96, 22.13, 22.76, 22.30, 21.48, 20.44, 19.32, 18.06, 16.64, 15.05, 13.25])
        L_298 = pd.Series([-3475, -4015, -4656, -5319, -5938, -6419, -6627, -6816, -6983, -7139, -7286, -7433, -7574, -7712])
        F_F0 = pd.Series([-3090, -3427, -3789, -4167, -4557, -4960, -5165, -5375, -5595, -5830, -6090, -6390, -6741, -7204])
        alpha = pd.Series([0.0114, 0.0568, 0.1233, 0.0666, -0.0120, -0.0346, -0.0398, -0.0427, -0.0436, -0.0428, -0.0405, -0.0368, -0.0314, -0.024])
        
        A1 = -3.67340
        B1 = -4143.5
        C1 =  10.24353
        D1 = 0.618943E-3
        E = 0
        #calculate the constants based on constants above and Temperature   
        A = A1 + 1/R * (Cp_298 - 298.15 * alpha)
        B = B1 + 1/R * (L_298 - 298.15 * Cp_298 + 298.15**2/2 * alpha)
        C = C1 + 1/R * (Cp_298 + (F_F0 - L_298) * 1/298.15)
        D = D1 - alpha/(2 * R)
        #calculate Pw
        
        PwTable_GV = pd.DataFrame({'A': A, 'B': B, 'C': C, 'D': D, 'E': E, 'W': W_GV})#
        PwTable_GV['T'] = T
        
        PwTable_GV['pH2O'] = PwTable_GV.apply(lambda x: PwCalc_GV1964(x['A'], x['B'], x['C'], x['D'], x['E'], x['T']), axis = 1)                          
        
        PwTable_GV.drop(['A', 'B', 'C', 'D', 'E', 'T'], axis = 1, inplace=True)
        PwDict_GV = pd.Series(PwTable_GV.pH2O.values,index=PwTable_GV.W).to_dict()
        W_GV, Pw_t = min(PwDict_GV.items(), key=lambda x: abs(Pw - x[1]))
        W = W_GV

    return W


def PwCalc(a, b, c, T):
    #use polynomial to calc. eq. partial pressure of H2O given T
    #Tabazadeh et al., 1997 GRL vol. 24 (15) Table 1. eq
        Pw_0 = math.exp(a + b/T + c/(T**2))
        Pw = np.round_(Pw_0, decimals = 5)
        return Pw
    
def PwCalc_GV1964(A,B,C,D,E,T):
    #Gmitro and Vermeulen 1964 AIChE Journal vol. 10 (5) pg. 740 746 eq. 16
        Pwlog = A * np.log(298.15/T) + B/T + C + D*T + E * np.power(T,2)
        Pw = np.exp(Pwlog) #units of partial pressure in atmospheres
        Pwa = Pw * 1013.25#conversion factor from atmospheres to mb
        return Pwa


def DensityCalc(perWt, Tc):
#density parameterization Oca et al., 2018 J. Chem. & Eng. Data vol. 63 (9)
        T = Tc + 273.15 #convert C to K
        PolyCoeff = [1022, -0.5076, 2.484E-4, 976.4, -1.015, 1, 237.8, 1, 1]
        Density = PolyCoeff[0] + PolyCoeff[1] * T + PolyCoeff[2] * T**2 + PolyCoeff[3] * perWt + PolyCoeff[4] + PolyCoeff[5] * perWt**2 
        Density_c = Density / 1000 #convert from kg/m3 to g/cm3
        Density_unc = 0.02 #uncertainty reported 
        
        if perWt >= 0.68:
            #use Washburn analytical tables of chemistry 1928 (0 C) similar to POPS internal temperatures ~ -5 C to +5 C when percent weight 
            Wi = np.linspace(0.68, 0.98, 31)
            W = pd.Series(Wi)
            rho = pd.Series([1.6059, 1.6176, 1.6293, 1.6411, 1.6529, 1.6648, 1.6768, 1.6888, 1.7008, 1.7128, 1.7247, 1.7365, 1.7482, 1.7597,
                1.7709, 1.7815, 1.7916, 1.8009, 1.8095, 1.8173, 1.8243, 1.8306, 1.8361, 1.8410, 1.8453, 1.8490, 1.8520, 1.8544, 1.8560, 1.8569, 1.8567])
          
            WDensityTable = pd.DataFrame({'rho': rho, 'W': W})#

            WDensityDict = pd.Series(WDensityTable.W.values,index=WDensityTable.rho).to_dict()
            
            Density_W, W = min(WDensityDict.items(), key=lambda x: abs(perWt - x[1]))
            
            #if W >0.6
            p1 = 473.52 + 4903.99 * W -11916.50 * np.power(W,2) + 15057.60 * np.power(W,3) - 6668.37 * np.power(W,4)
            p2 =  250.52 +  5733.14* W - 13138.14 * np.power(W,2) + 15565.78 * np.power(W,3) - 6618.70* np.power(W,4)
            
            Density = p1 + (p2-p1) * ((T - 273.15)/69) #density in kg/m3 want it in g cm-3
            Density_c = Density/1000
        
            Density_unc = (Density_c - Density_W)/Density_c
        return Density_c, Density_unc
    
    
def Plume(LaunchNo, Flight, Altitude):
        #determine based on Launch (TR2Ex or B2SAP) if telemetered data had 15 or 20 particle size bins
        if (LaunchNo == 'la223'):
            composition = 'Sulfate'
        else:
            composition = 'Sulfate36'
        return composition
 
    #calculate dry surface area
    
def CalcSurfArea(Composition, B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12, B13, B14, B15, B16, B17, B18, B19, B20, B21, B22, B23, B24, B25, B26, B27, B28, B29, B30, B31, B32, B33, B34, B35, B36):
        dp = DiaLookUpTable(Composition)
        if Composition == 'Sulfate36':

                ndp = [B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12, B13, B14, B15, B16, B17, B18, B19, B20, B21, B22, B23, B24, B25, B26, B27, B28, B29, B30, B31, B32, B33, B34, B35, B36] 
        else:
                ndp = [B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12, B13, B14, B15] 
                
        Conc = pd.Series(ndp) # cm-3
        Rad =  pd.Series(np.divide(dp,2)) #units are nm
        Area = np.pi*4*np.power(Rad,2)
        Vol = np.pi*4/3*np.power(Rad,3)
        DrySurfaceArea = (Conc.mul(Area)).sum()*1E-6
        DryVolume = (Conc.mul(Vol)).sum()* 1E-9
        
        return DrySurfaceArea, DryVolume # units are um2 cm-3 and um^3 cm^-3


#calculate effective radius. computationally intensive
def eRadCalc(Composition, B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12, B13, B14, B15, B16, B17, B18, B19, B20, B21, B22, B23, B24, B25, B26, B27, B28, B29, B30, B31, B32, B33, B34, B35, B36):

    dp = DiaLookUpTable(Composition)
   
    if Composition == 'Sulfate36':
        ndp = [B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12, B13, B14, B15, B16, B17, B18, B19, B20, B21, B22, B23, B24, B25, B26, B27, B28, B29, B30, B31, B32, B33, B34, B35, B36] 
    
    else:
        ndp = [B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12, B13, B14, B15] 
        
    Conc = pd.Series(ndp)
    Rad =  pd.Series(np.divide(dp,2))
    r3 = np.power(Rad,3)
    r2 = np.power(Rad,2)
    m3= (Conc.mul(r3)).sum()
    m2= (Conc.mul(r2)).sum()
    Rad = m3/m2

    return Rad

def MassBCalc(LaunchNo, Composition, perwt_pops, LFEtempC, Pressure, AirTemp, B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12, B13, B14, B15, B16, B17, B18, B19, B20, B21, B22, B23, B24, B25, B26, B27, B28, B29, B30, B31, B32, B33, B34, B35, B36):
    
    dp = DiaLookUpTable(Composition)
    
    #constants
    Rgas = 287.058 #J K-1 kg-1 or Pa m3 K-1 kg-1
    R_unv = 8.3144 #m3 Pa K-1 mol -1
    convFac = 1E6 #g to ug convert mass of aerosols
    Pressure = Pressure * 100  #convert Pressure hPa to Pa
    VertRes = 100 #(m) vertical resolution
    
    
    
    if Composition == 'Sulfate':
        ndp = [B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12, B13, B14, B15] 
        dp_unc = [0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15]

    else:
         ndp = [B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12, B13, B14, B15, B16, B17, B18, B19, B20, B21, B22, B23, B24, B25, B26, B27, B28, B29, B30, B31, B32, B33, B34, B35, B36] 
         dp_unc = [0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.15,  0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15]

    Conc = pd.Series(ndp)
    Rad =  pd.Series(np.divide(dp,2))
    dp_Unc = pd.Series(dp_unc)
    
    V = np.pi*4/3*np.power(Rad,3)
    Vol_p = Conc.mul(V)
    Vol = Vol_p.sum()
    #volume uncertainty 
    #propagate per particle volume uncertainty (using dp & power formula)
    Vol_p_u = Vol_p*(dp_Unc*3)
    #propagate total volume uncertainty (using per particle volume uncertainty & addition formula)
    Vol_unc_a = ((Vol_p_u**2).sum())**(0.5)
    #calculate relative uncertainty 
    Vol_unc = Vol_unc_a/Vol # a decimal value (%/100)
    
    #calculate uncertainty in density
    [Density, Density_calc_unc]=  DensityCalc(perwt_pops, LFEtempC)
    Density_unc = np.sqrt(0.06**2 + 0.015**2 + 0.02**2 + Density_calc_unc**2) # total uncertainty including uncertainty in H2O, in Temperature, in percent wt calculation and in density calculation
    #propagate uncertainty (volume and density - multiplication formula)
    Unc = ((Vol_unc)**2 + (Density_unc)**2)**(0.5)
    #calculate mass and mass mixing ratios
    Mass = Vol * Density *1E6 *1E-21 #nm3 -> cm3 aerosol   cm3 -> m3  air; 1.8 g cm3 density of sulfate aerosol. final units g H2SO4 / ambient m3 air 
    Mass_ugpkgSTP = Mass / Pressure * Rgas * AirTemp *1E6 #g m-3 Pa-1 * K * Pa  m3 K-1 kg -1 *ug kg-1 aerosol in air
    MassSm2 = Mass * VertRes /98.079 * 32.065 #calculate mass column (units are g S/m2)
    
    #calculate mol/mol air
    mol_per_vol = Vol * Density / 98.08 * 1E6 * 1E-21 # final units mol/ ambient m3
    molpmolair =  mol_per_vol / Pressure * R_unv * AirTemp 
    #MassSm2 = molpmolair *2.69E25/6.022E23 * Pressure / AirTemp * 273.15 / 100000 * 32.065 *VertRes 

    return MassSm2, Mass_ugpkgSTP, Unc 

#Use the look-up table to find the particle diameter and dLogDp calculated from POPS signal 
def DiaLookUpTable(Composition):
    file = '/Users/asher/NOAAweb/NZ_Paper_IOR.csv' #'/Users/easher/Documents/NOAAweb/POPS_Sizes.csv'
    df1=pd.read_csv(file,sep=',', dtype=None, engine='python')

    if Composition == 'Sulfate36':
        dp_in = df1[(df1.Composition == 'Sulfate') & (df1.Binning == 'Manual36')]
       
        #if you do not want to use a look up table, you can assign sizes here as a list
        dp =  np.array(dp_in.Diameter*1000).tolist()

    else:
        dp_in = df1[(df1.Composition == 'Sulfate') & (df1.Binning == 'Manual')]
        dp = np.array(dp_in.Diameter*1000).tolist()
        
    del dp_in
    
    return dp

def Steele_Hamill_calcDamb(Composition, Fpops, rho_pops, Famb, rho_amb, perwt_pops, perwt_amb):
#steele & Hamill 1981 eq 5) 4/3 Pi * r3_amb * rho_amb = ma + mw = 100 ma/ W %
#ma should be the same measured on POPS or in ambient air, so...
#ma = W %/100 * 4/3 pi * r3_pops * rho_pops (or d instead of r, as shown below. This function returns the same result as the function below)
    d_pops = DiaLookUpTable(Composition)
    dpAmb = []
        
    for i in d_pops:
        r_pops = i * 0.5
        r_amb3 = 0.75 * np.pi * rho_amb * perwt_pops * 0.01 * 1.3333333333 * np.pi * np.power(r_pops, 3) * rho_pops
        Damb = np.cbrt(r_amb3) * 2
        dpAmb.append(Damb)
        
    dpAmbn= np.array(dpAmb).tolist()


def Steele_Hamill_1981_J1995_calcDamb(Composition, Fpops, rho_pops, Famb, rho_amb):
#calculate ambient aerosol diameter for H2SO4 specifically 
#This calculation is identical to method using Steele & Hamill 1981 (above). It assumes that particles are at equilibrium both at the time of measurement as well as in ambient air,
#and that only H2O, not H2SO4 is lost from particles during sampling. Also used by Jonsson et al., 1995 J. of Atmos. & Oceanic Tech. Vol. 12 (1), as discussed. in Asher et al.
    
    dp = DiaLookUpTable(Composition)
    dpAmb = []
        
    for i in dp:
        Dpops = i
        Damb = Dpops*(Fpops*rho_pops/(Famb*rho_amb))**(1/3)
        dpAmb.append(Damb)
    dpAmbn= np.array(dpAmb).tolist()
       
    return dpAmbn

def VPsca(Wavelength, IR, LaunchNo, Composition, RH, T, Fpops, rho_pops, Famb, rho_amb, B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12, B13, B14, B15, B16, B17, B18, B19, B20):
    dp = DiaLookUpTable(Composition)
    if Composition == 'Sulfate20':
        ndp = [B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12, B13, B14, B15, B16, B17, B18, B19, B20] 
    else:
        ndp = [B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12, B13, B14, B15] 
        
    #dpAmbnp_K = KKcalcDamb(RH, T, Composition)
    dpAmbnp_SH = Steele_Hamill_1981_J1995_calcDamb(Composition, Fpops, rho_pops, Famb, rho_amb) #Steele and Hamill, 1981 method, also used by Jonsson et al. 1995. F is % wt., rho is density.
    
    dp_m = dp
    
    if LaunchNo == 'run004':
        ndp = [B3, B4, B5, B6, B7, B8, B9, B10, B11, B12, B13, B14, B15, B16, B17, B18, B19, B20]
        #dpAmbnp_K = dpAmbnp_K[2:]
        dpAmbnp_SH = dpAmbnp_SH[2:]
        dp_m = dp_m[2:]
        
    [Bext_m, Bsca_m, Babs_m, bigG_m, Bpr_m, Bback_m, Bratio_m] = PyMieScatt.Mie_SD(IR, Wavelength, dp_m, ndp, nMedium=1.0, interpolate=True, SMPS = True,  asDict=False) 
    #[Bext_K, Bsca_K, Babs_K, bigG_K, Bpr_K, Bback_K, Bratio_K] = PyMieScatt.Mie_SD(IR, Wavelength, dpAmbnp_K, ndp, nMedium=1.0, interpolate=True, SMPS = True,  asDict=False) 
    [Bext_SH, Bsca_SH, Babs_SH, bigG_SH, Bpr_SH, Bback_SH, Bratio_SH] = PyMieScatt.Mie_SD(IR, Wavelength, dpAmbnp_SH, ndp, nMedium=1.0, interpolate=True, SMPS = True,  asDict=False) 
    #PyMieScatt provides extinction is in megameters-1. To get to km-1 divide by 1000
    Bext_m = Bext_m/1000
    #Bext_K = Bext_K/1000
    Bext_SH = Bext_SH/1000
    return Bext_m, Bext_SH #units are km-1

def DensityCalc(perWt, Tc):
#density parameterization Oca et al., 2018 J. Chem. & Eng. Data vol. 63 (9)
        T = Tc + 273.15 #convert C to K
        PolyCoeff = [1022, -0.5076, 2.484E-4, 976.4, -1.015, 1, 237.8, 1, 1]
        Density = PolyCoeff[0] + PolyCoeff[1] * T + PolyCoeff[2] * T**2 + PolyCoeff[3] * perWt + PolyCoeff[4] + PolyCoeff[5] * perWt**2 
        Density_c = Density / 1000 #convert from kg/m3 to g/cm3
        Density_unc = 0.02 #uncertainty reported 
        
        if perWt >= 0.68:
            #use Washburn analytical tables of chemistry 1928 (0 C) similar to POPS internal temperatures ~ -5 C to +5 C when percent weight 
            Wi = np.linspace(0.68, 0.98, 31)
            W = pd.Series(Wi)
            rho = pd.Series([1.6059, 1.6176, 1.6293, 1.6411, 1.6529, 1.6648, 1.6768, 1.6888, 1.7008, 1.7128, 1.7247, 1.7365, 1.7482, 1.7597,
                1.7709, 1.7815, 1.7916, 1.8009, 1.8095, 1.8173, 1.8243, 1.8306, 1.8361, 1.8410, 1.8453, 1.8490, 1.8520, 1.8544, 1.8560, 1.8569, 1.8567])
          
            WDensityTable = pd.DataFrame({'rho': rho, 'W': W})#

            WDensityDict = pd.Series(WDensityTable.W.values,index=WDensityTable.rho).to_dict()
            
            Density_W, W = min(WDensityDict.items(), key=lambda x: abs(perWt - x[1]))
            
            #if W >0.6
            p1 = 473.52 + 4903.99 * W -11916.50 * np.power(W,2) + 15057.60 * np.power(W,3) - 6668.37 * np.power(W,4)
            p2 =  250.52 +  5733.14* W - 13138.14 * np.power(W,2) + 15565.78 * np.power(W,3) - 6618.70* np.power(W,4)
            
            Density = p1 + (p2-p1) * ((T - 273.15)/69) #density in kg/m3 want it in g cm-3
            Density_c = Density/1000
        
            Density_unc = (Density_c - Density_W)/Density_c
        return Density_c, Density_unc
    
def Velocity(press, tempC, part_radius_nm, part_density):
    if np.isnan(part_radius_nm):
        velocity_meters_p_day = np.NaN
        time_spent_to_go_100m = np.NaN
    else:
        temp = tempC + 273.15
        part_radius = part_radius_nm * 1E-7 #units in cm
        rair=2.87e6
        grav=981.
        bvis=1.458e-5
        suth=110.4
    
        #Find mean Free Path in cm from formula U.S. Std. Atmos. 1976, pg. 17
        xmfpth = 2.33e-5 * temp / press

        #Find viscosity in "poise" from formula U.S. Std. Atmos. 1976, pg. 19
        viscos = bvis * (temp**1.5) / (suth + temp)

        #Units - Density: gm cm-3;  Press: dyne cm-2 = 0.001 mb, Rair: ergs K-1 gm-1;  T: K
        densair = 1e3 * press / (rair * temp)
	
        beta = 1.257 + 0.4 * np.exp(-1.1 * part_radius / xmfpth)
	
        alpha = 1 + beta * xmfpth / part_radius
	
        velocity = 2 * part_radius * part_radius * (part_density - densair) * grav * alpha / (9. * viscos) #cm/s
        velocity_meters_p_day = velocity * 0.01 * 86400 
        time_spent_to_go_100m = 100/velocity_meters_p_day
    
        return velocity_meters_p_day, time_spent_to_go_100m


def MLOlidar(path):
    os.chdir(path)
    #os.chdir('/Users/asher/Documents/AnalysesInProgress/MLSdailyV5subset/')
    filelist = glob.glob('*')

    MLO_lidar_f = pd.DataFrame()

    for file in filelist:

        fn = file
        print(file)
        # #netcdf method
        ds = nc.Dataset(fn, "r")
        print(ds.variables)
        #Bpops20bins = ds['Dp20'][:]
        
        #fill value  is NaN
        bsr = ds['backscatter_ratio'][:]
        date = ds['datetime'][:] #degrees N dim (event id)
        rho = ds['density'][:] #degrees E dim(event id)
        altitude = ds['altitude'][:] #km ASL dim (event id)
        bsr_err = ds['backscatter_ratio_erro'][:] #dims(event_id_dim, altitude_dim)
        ds.close()

        #effective_radius_cr = np.ma.array(effective_radius, mask = CloudMask)
        MLOlidar = pd.DataFrame(bsr[1]) #this is the profile on April 27
        MLOlidar['Altitude (km)'] = altitude/1000 #km
        MLOlidar['Density'] = rho[1]
        MLOlidar['Date'] = date[1]
        MLOlidar.rename(columns={0: "Backscatter Ratio"}, inplace=True)
        MLO_lidar_f = pd.concat([MLO_lidar_f, MLOlidar], axis=0)  
    
    return MLO_lidar_f



#xticks and xticklables
xticks1 = [ -274, -244, -213, -183, -152, -121, -91, -60, -30, 1, 31, 60, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365, 396, 424, 455,485, 516, 546, 577, 608, 638, 669, 700, 731, 760, 791, 821, 852, 882, 913, 944, 974]
xticklabs1 = [ 'Apr', 'May', 'Jun','Jul', 'Aug', 'Sep','Oct','Nov','Dec', '2022', 'Feb', 'Mar', 'Apr', 'May','Jun','Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec', '2023', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec', '2024', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep']
xticklabs2 = [ '', 'May', '','Jul', '', 'Sep','','Nov','', '2022', '', 'Mar', '', 'May','','Jul', '', 'Sep', '', 'Nov', '', '2023', '', 'Mar', '', 'May', '', 'Jul', '', 'Sep', '', 'Nov', '', '2024', '', 'Mar', '', 'May']


xticks2 = xticks1
xticks3 = [  -244,  -183, -121, -60,  1,  60,  120,  181,  243,  304,  365,  424, 485,  546,  608,  669,  731,  791,  852,  913,  974]
xticklabs3 = [ 'Jun', 'Jul',  'Sep','Nov', '2022', 'Mar', 'May','Jul', 'Sep', 'Nov', '2023',  'Mar', 'May',  'Jul',  'Sep',  'Nov', '2024', 'Mar', 'May', 'Jul', 'Sept']

xticks4 = [-2192, -1826, -1461, -1096, -731, -365, 0, 365, 730, 1096, 1461]
xticklabs4 = ['2016', '2017', '2018', '2019', '2020', '2021', '2022', '2023', '2024', '2025',  '2026']

xticks5 = [-6575, -6209, -5844, -5479, -5114,-4748, -4383, -4018, -3653, -3287, -2922,  -2557, -2192, -1826, -1461, -1096, -731, -365, 0, 365, 730, 1096, 1461]
xticklabs5 = ['2004', '2005', '2006', '2007', '2008', '2009', '2010', '2011', '2012', '2013', '2014', '2015', '2016', '2017', '2018', '2019', '2020', '2021', '2022', '2023', '2024', '2025', '2026']
xticklabs5 = ['', '2005', '', '', '', '', '2010', '', '', '', '', '2015', '', '', '', '', '2020', '', '', '', '', '2025', '']


xticks1 = [ -274, -244, -213, -183, -152, -121, -91, -60, -30, 1, 31, 60, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365, 396, 424, 455,485, 516, 546, 577, 608, 638, 669, 700, 731, 760, 791, 821, 852]
xticklabs1 = [ 'A', 'M', 'J','J', 'A', 'S','O','N','D', '2022', 'F', 'M', 'A', 'M','J','J', 'A', 'S', 'O', 'N', 'D', '2023', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D', '2024', 'F', 'M', 'A', 'M']



bInd1 = 9
bInd2 = 21
bInd3 = 33

b2Ind1 = 9
b2Ind2 = 21
b2Ind3 = 33

#Add alt labels
AltLabels1 = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0", "1.1","1.2","1.3","1.4", "1.5", "1.6", "1.7", "1.8", "1.9", "2.0", "2.1", "2.2","2.3","2.4","2.5","2.6", "2.7", "2.8", "2.9", "3.0",
                "3.1", "3.2", "3.3", "3.4", "3.5", "3.6", "3.7", "3.8", "3.9", "4.0", "4.1","4.2","4.3","4.4", "4.5", "4.6", "4.7", "4.8", "4.9", "5.0", "5.1", "5.2","5.3","5.4","5.5","5.6", "5.7", "5.8", "5.9", "6.0",
                  "6.1", "6.2", "6.3", "6.4", "6.5", "6.6", "6.7", "6.8", "6.9", "7.0", "7.1","7.2","7.3","7.4", "7.5", "7.6", "7.7", "7.8", "7.9", "8.0", "8.1", "8.2","8.3","8.4","8.5","8.6", "8.7", "8.8", "8.9", "9.0",
                  "9.1", "9.2", "9.3", "9.4", "9.5", "9.6", "9.7", "9.8", "9.9", "10.0", "10.1","10.2","10.3","10.4", "10.5", "10.6", "10.7", "10.8", "10.9", "11.0", "11.1", "11.2", "11.3", "11.4", "11.5", "11.6", "11.7", "11.8", "11.9", "12.0",
                  "12.1", "12.2", "12.3", "12.4", "12.5", "12.6", "12.7", "12.8", "12.9", "13.0", "13.1","13.2","13.3","13.4", "13.5", "13.6", "13.7", "13.8", "13.9", "14.0", "14.1", "14.2", "14.3", "14.4", "14.5", "14.6", "14.7", "14.8", "14.9", "15.0",
                  "15.1", "15.2", "15.3", "15.4", "15.5", "15.6", "15.7", "15.8", "15.9", "16.0", "16.1","16.2","16.3","16.4", "16.5", "16.6", "16.7", "16.8", "16.9", "17.0", "17.1", "17.2", "17.3", "17.4", "17.5", "17.6", "17.7", "17.8", "17.9", "18.0",
                  "18.1", "18.2", "18.3", "18.4", "18.5", "18.6", "18.7", "18.8", "18.9", "19.0", "19.1","19.2","19.3","19.4", "19.5", "19.6", "19.7", "19.8", "19.9", "20.0", "20.1", "20.2", "20.3", "20.4", "20.5", "20.6", "20.7", "20.8", "20.9", "21.0",
                  "21.1","21.2","21.3","21.4", "21.5", "21.6", "21.7", "21.8", "21.9", "22.0", "22.1", "22.2", "22.3", "22.4", "22.5", "22.6", "22.7", "22.8", "22.9", "23.0", "23.1", "23.2", "23.3", "23.4", "23.5", "23.6", "23.7", "23.8", "23.9", "24.0", 
                  "24.1","24.2","24.3","24.4", "24.5", "24.6", "24.7", "24.8", "24.9", "25.0", "25.1", "25.2", "25.3", "25.4", "25.5", "25.6", "25.7", "25.8", "25.9", "26.0", "26.1", "26.2", "26.3", "26.4", "26.5", "26.6", "26.7", "26.8", "26.9", "27.0",
                  "27.1","27.2","27.3","27.4", "27.5", "27.6", "27.7", "27.8", "27.9", "28.0", "28.1", "28.2", "28.3", "28.4", "28.5", "28.6", "28.7", "28.8", "28.9", "29.0", "29.1", "29.2", "29.3", "29.4", "29.5", "29.6", "29.7", "29.8", "29.9", "30.0"]
AvertBins1 = np.linspace(0.05, 30.05, 301)

AltLabels = ["0.5", "1.5", "2.5", "3.5", "4.5", "5.5", "6.5", "7.5", "8.5", "9.5", "10.5", "11.5", "12.5", "13.5", "14.5", "15.5", "16.5", "17.5", "18.5", "19.5", "20.5", "21.5", "22.5", "23.5", "24.5", "25.5", "26.5", "27.5", "28.5", "29.5"]
AvertBins = np.linspace(0, 30, 31)
     
#define variables

#pull in POPS data (3 files for now...extend record in Figure 4)
df1NZ_POPS = getPOPSdf(AvertBins)

#pull MLO lidar backscaattering data
path = '/Users/asher/Documents/CurrentDocs/MLOlidar/InUse'
MLOlidar = MLOlidar(path)

#SAT_PLOTS = 0

ThetaLabels = ['350', '450', '550', '650',  '750']
theta_a =   300 #295 # 307.5 
theta_b =   800 #795 # 782.5 
theta_bins =  6 #11 # 27 

#read in SH tropical ZM with time...


#FIGURE 2
path = '/Users/asher/Documents/AGUAnalysisFiles/MLS_ZM/'
os.chdir(path)
      
filelist = glob.glob('*.csv')
for file in filelist:
            
    print(file)
    
    #read in fle2 H2O dataset 
    # #load csvs of balloon data created from this script FLE2
    df_w0=pd.read_csv('/Users/asher/Documents/AGUAnalysisFiles/balloon_FPH_CFH_w_alt_v1.csv', delimiter = ',', dtype=None, low_memory=False) #balloon_FPH_CFH_w_alt.csv

    try:
        #df_w0 =  df_w0[df_w0['H2O_Flag'] == 1]
        df_w0 =  df_w0[df_w0['Altitude (km)'] >= 0.5]
    except:
        #df_w0 =  df_w0[df_w0['Fl'] == 1]
        df_w0 =  df_w0[df_w0['Altitude (km)'] >= 0.5]
        
    df_w0['Press (hPa)'] = df_w0['Press [hPa]']
    df_w0['DaysSinceHT'] = df_w0.apply(lambda x: conDS2D(x['Launch'], x['Measurement']), axis=1)
    df_w0a = df_w0
    df_p0 = df_w0
    df_w0['Measurement'] = 'H2O (ppmv)' 
    df_p0 =  df_p0[df_p0['DaysSinceHT'] != 0]
    if file == 'MLS_SH_Tropics_ZM.csv':
        df_p0 = df_p0 [df_p0['Launch_Latitude'] >= -25]
        df_p0 = df_p0 [df_p0['Launch_Latitude'] < -5]
    if file == 'MLS_NH_Tropics_ZM.csv':
        df_p0 = df_p0 [df_p0['Launch_Latitude'] > 5]
        df_p0 = df_p0 [df_p0['Launch_Latitude'] <= 25]
    if file == 'MLS_SH_Mid_Lat_ZM.csv':
        df_p0 = df_p0 [df_p0['Launch_Latitude'] >= -50]
        df_p0 = df_p0 [df_p0['Launch_Latitude'] < -25]
    if file == 'MLS_NH_Mid_Lat_ZM.csv':
        df_p0 = df_p0 [df_p0['Launch_Latitude'] > 25]
        df_p0 = df_p0 [df_p0['Launch_Latitude'] <= 50]
    if file == 'MLS_NH_Polar_ZM.csv':
        df_p0 = df_p0 [df_p0['Launch_Latitude'] >= 65]
        df_p0 = df_p0 [df_p0['Launch_Latitude'] < 90]
    if file == 'MLS_SH_Polar_ZM.csv':
        df_p0 = df_p0 [df_p0['Launch_Latitude'] > -90]
        df_p0 = df_p0 [df_p0['Launch_Latitude'] <= -65]
    df_MLS = pd.read_csv(file, dtype=None, low_memory=False)
    #MLS_10hPa_pzm_ts.csv'
    df_MLS.index = df_MLS['Theta']
    df_MLS.drop(columns=df_MLS.columns[0], axis=1,  inplace=True)

    valvars = df_MLS.columns
    df_MLS['Theta'] = df_MLS.index

    df_curt_unpivot = pd.melt(df_MLS, id_vars='Theta', value_vars= valvars, var_name = 'DateString', value_name = 'H2O (ppmv)')
    df_curt_unpivot['Measurement'] = 'MLS'
    df_curt_unpivot['DaysSinceHT'] = df_curt_unpivot.apply(lambda x: conDS2D(x['DateString'], x['Measurement']), axis=1)
    df_curt_unpivot.dropna(axis=0, inplace = True)
    #df_curt_unpivot['Datetime'] = df_curt_unpivot['Datetime'].astype(float)

    c1_arr = np.array(df_curt_unpivot['H2O (ppmv)'])
    dat1 = np.array(df_curt_unpivot['DaysSinceHT'])
    theta = np.array(df_curt_unpivot['Theta'])

    yi = np.linspace(380, 2600, 1000)
    xi = np.linspace(-15, 800, 1000)

    zi = griddata((dat1, theta), c1_arr, (xi[None, :], yi[:, None]), method='cubic')


path = '/Users/asher/Documents/AGUAnalysisFiles/SAGEIII_ZM/'
os.chdir(path)
      
filelist = glob.glob('*.csv')
for file in filelist:

    print(file)

    #ADD/CREATE A THETA PRODUCT...
    # #load csvs of balloon data created from this script FLE2
    df_a0=pd.read_csv('/Users/asher/Documents/AGUAnalysisFiles/balloon_aer_w_alt_v3.csv', delimiter = ',', dtype=None, low_memory=False) #previously v2, use v3 to plot extinction
    df_a0['Theta_K'] = df_a0['Theta (K)']
    df_a0['Measurement'] = 'Aerosol'
    df_a0['DaysSinceHT'] = df_a0.apply(lambda x: conDS2D(x['Date'], x['Measurement']), axis=1)
    df_a0['DateTime'] = df_a0.apply(lambda x: conDS2DT(x['Date'], x['Measurement']), axis=1)
    df_p0 = df_a0
    df_a1a = df_a0
    df_p0['Launch_Latitude'] = df_p0.apply(lambda x: Loc2Lat(x['Location']), axis=1)
    
    if file == 'SAGEIII_SH_15S-25S_ZM.csv':
        df_p0 = df_p0 [df_p0['Launch_Latitude'] >= -25]
        df_p0 = df_p0 [df_p0['Launch_Latitude'] < -15]
    elif file == 'SAGEIII_NH_15N-25N_ZM.csv':
        df_p0 = df_p0 [df_p0['Launch_Latitude'] > 15]
        df_p0 = df_p0 [df_p0['Launch_Latitude'] <= 25]
    elif file == 'SAGEIII_SH_40S-50S_ZM.csv':
        df_p0 = df_p0 [df_p0['Launch_Latitude'] >= -50]
        df_p0 = df_p0 [df_p0['Launch_Latitude'] < -40]
    elif file == 'SAGEIII_NH_35N-45N_ZM.csv':
        df_p0 = df_p0 [df_p0['Launch_Latitude'] > 35]
        df_p0 = df_p0 [df_p0['Launch_Latitude'] <= 45]

    df_SAGE = pd.read_csv(file, dtype=None, low_memory=False)
    #MLS_10hPa_pzm_ts.csv'
    df_SAGE.index = df_SAGE['Altitude (km)']
    df_SAGE.drop(columns=df_SAGE.columns[0], axis=1,  inplace=True)

    valvars = df_SAGE.columns
    df_SAGE['Altitude (km)'] = df_SAGE.index
    df_curt_unpivot = df_SAGE #already in long format
    
    df_curt_unpivot['Measurement'] = 'SAGE'
    df_curt_unpivot['DateString'] =  df_curt_unpivot.apply(lambda x: YrM2DS(x['Year'], x['Month']), axis=1)
    df_curt_unpivot['DaysSinceHT'] = df_curt_unpivot.apply(lambda x: conDS2D(x['DateString'], x['Measurement']), axis=1)
    df_curt_unpivot['DateTime'] = df_curt_unpivot.apply(lambda x: conDS2DT(x['DateString'], x['Measurement']), axis=1)
    df_curt_unpivot.dropna(axis=0, inplace = True)
    
    c1_arr = np.array(df_curt_unpivot['Mean Aerosol Effective Radius'])
    dat1 = np.array(df_curt_unpivot['DaysSinceHT'])
    alt = np.array(df_curt_unpivot['Altitude (km)'])

    yi = np.linspace(0.1, 30.0, 1000)
    xi = np.linspace(-100, 800, 1000)

    zi = griddata((dat1, alt), c1_arr, (xi[None, :], yi[:, None]), method='cubic')



palette_a = {"Lower Stratosphere": "rosybrown",
             "Lower Middle Stratosphere": "blue",
             "Middle Stratosphere": "gray",
             "Lowermost Stratosphere": "brown",
             "Upper Troposphere": "black"}

palette_b = {"Boulder": "blue",
             "Hilo": "mediumseagreen",
             "SanJose":"cyan",
             "Reunion":"deepskyblue",
             "Lauder": "darkorchid"}


#COLORS FOR FIGURE 2 and FIGURE S3 (based on location)
palette_b = {"Lauder": "#9932CC", #dark orchid#"#cc78bc", 
            "Reunion": "#B8860B", #"#d55e00", vermillion #red "#de8f05", #orange
            "SanJose": "#00bfff", #deepskyblue "#87ceeb", #sky blue
            "Hilo": "#3cb371", #mediumseagreengreen
            "Boulder": "#0000ff"} # blue

palette_c = {"16-20km": "firebrick",
             "20-24km": "cornflowerblue",
             "24-28km": "darkorchid"}

#used for the two year later plot...
#read in in MLS climatology 2004-2021 data +-2 sigma 
MLSfile = '/Users/asher/Documents/CurrentDocs/MLSClimatology.csv' 
df_MLS = pd.read_csv(MLSfile,sep=',', dtype=None, engine='python')
MLSsigmafile = '/Users/asher/Documents/CurrentDocs/MLSClimatology_std2sigma.csv' #'/Users/easher/Documents/NOAAweb/POPS_Sizes.csv'
df_MLSsigma = pd.read_csv(MLSsigmafile,sep=',', dtype=None, engine='python')

df_MLS_w = pd.melt(df_MLS, id_vars=['Location', 'Pressure'],  var_name = 'Month', value_name = 'H2O (ppmv)')
df_MLSsigma_w = pd.melt(df_MLSsigma, id_vars=['Location', 'Pressure'],  var_name = 'Month', value_name = 'H2O (ppmv) 2sigma')
df_MLS_f = pd.merge(df_MLS_w,df_MLSsigma_w, how='left', on=['Location', 'Month', 'Pressure'])
df_MLS_f  = df_MLS_f [df_MLS_f ['Pressure'] < 300]
df_MLS_f['Month'] = pd.to_numeric(df_MLS_f['Month'], errors='coerce').fillna(0)
df_MLS_f['H2O_u'] = df_MLS_f['H2O (ppmv)'] + df_MLS_f['H2O (ppmv) 2sigma'] 
df_MLS_f['H2O_l'] = df_MLS_f['H2O (ppmv)'] - df_MLS_f['H2O (ppmv) 2sigma'] 

df_MLS_f["Location"] = df_MLS_f["Location"].str.replace("Barrow", "Utqiagvik", case = False) 
df_MLS_f["Location"] = df_MLS_f["Location"].str.replace("San Jose", "SanJose", case = False)
df_MLS_f["Location"] = df_MLS_f["Location"].str.replace("Scott Base", "Antarctica", case = False)  
df_MLS_f = df_MLS_f.sort_values(['Pressure', 'Location', 'Month'])

#import ACE-FTS data
ACE_FTS_N2O = 1


path = '/Users/asher/Documents/CurrentDocs/'
os.chdir(path)
Com_file = 'Combined_N2O_NH.nc'

if ACE_FTS_N2O == 1:
        N2O = pd.DataFrame()
        
        fn = Com_file
        ds = nc.Dataset(fn, "r")
        print(ds.variables)

        n2o = ds['N2O_combined'][:] #units ppbv (time, theta)
        theta = ds['Theta'][:] #unit K (tehta levels = 2)
        time = ds['Time'][:] #unit Year, 480 = n
        ds.close()
        

        ACE_FTS_df = pd.DataFrame(n2o)
        ACE_FTS_df.columns = ['500', '650']
        ACE_FTS_df['Year'] = pd.DataFrame(time)
        df_n2o_Com = pd.melt(ACE_FTS_df, id_vars=['Year'],  var_name = 'Theta', value_name = 'N2O (ppbv)')
        df_n2o_Com['DSHT'] = df_n2o_Com.apply(lambda x: conv_fract_year_DSHT(x['Year']), axis=1)

df_n2o_Com = df_n2o_Com[df_n2o_Com['Year'] > 2021]
df_n2o_Com_500 = df_n2o_Com[df_n2o_Com['Theta'] == '500']
df_n2o_Com_650 = df_n2o_Com[df_n2o_Com['Theta'] == '650']

path = '/Users/asher/Documents/CurrentDocs/'
os.chdir(path)
ACE_file = 'ACE_N2O_NH.nc'

if ACE_FTS_N2O == 1:
        N2O = pd.DataFrame()
        
        fn = ACE_file
        ds = nc.Dataset(fn, "r")
        print(ds.variables)

        n2o = ds['N2O_ACE'][:] #units ppbv (time, theta)
        theta = ds['Theta'][:] #unit K (tehta levels = 2)
        time = ds['Time'][:] #unit Year, 480 = n
        ds.close()
        

        ACE_FTS_df = pd.DataFrame(n2o)
        ACE_FTS_df.columns = ['500', '650']
        ACE_FTS_df['Year'] = pd.DataFrame(time)
        df_n2o_ACE = pd.melt(ACE_FTS_df, id_vars=['Year'],  var_name = 'Theta', value_name = 'N2O (ppbv)')
        df_n2o_ACE['DSHT'] = df_n2o_ACE.apply(lambda x: conv_fract_year_DSHT(x['Year']), axis=1)

df_n2o_ACE = df_n2o_ACE[df_n2o_ACE['Year'] > 2021]
# g = seaborn.relplot(x="DSHT", y="N2O (ppbv)", kind='line',  orient='x', marker = 'o',
#         hue = 'Theta', hue_order = ['500', '650' ], style = 'Theta',  palette = 'colorblind', 
#         legend=True, err_style = 'bars', data= df_n2o_ACE, facet_kws={'sharey': False, 'sharex': True})

df_n2o_ACE_500 = df_n2o_ACE[df_n2o_ACE['Theta'] == '500']
df_n2o_ACE_650 = df_n2o_ACE[df_n2o_ACE['Theta'] == '650']

#import AIRCORE data and compare it to Boulder profiles from similar time period...
path_aircore_n2o = '/Users/asher/Documents/AnalysesInProgress/Aircore/N2Oprofiles/'
os.chdir(path_aircore_n2o)
filelist_aircore = glob.glob('*.txt')
df_n2o = pd.DataFrame()
count = 0

for file in filelist_aircore:
            
    print(file)
            

    count = count+1

    try: # no header
        df1=pd.read_csv(file, delimiter = ',', dtype=None, low_memory=False) #header = FLE_header, names = FLE_colnames,
    except:
            print('Warning: fileread did not work')
    df1['Location'] = 'Boulder'
    df1[['Date', 'DaysSinceHT']] = df1.apply(lambda x: pd.Series(DT2D(x['DateTime(yyyy-mm-dd HH:MM:SS)'])),  axis=1)
    #df1 = df1[df1['DaysSinceHT'] > -300]
    #df1 = df1[df1['DaysSinceHT'] < 1000 ]
    df1['Altitude (km)'] = df1[' Alt(m)']/1000
    df1['Theta_K'] = df1.apply(lambda x: calcTheta(x[' T(C)'], x[' Pressure(mb)']), axis = 1)
    df_n2o = pd.concat([df_n2o, df1], ignore_index=True)

df_n2o['AtmosLayer'] = df_n2o.apply(lambda x: StratTrop_aircore(x['Theta_K']), axis=1)

df_n2o_2023 = df_n2o[df_n2o['DaysSinceHT'] > 550] 
df_n2o_2023 = df_n2o_2023[df_n2o_2023['DaysSinceHT'] < 1000] 

df_n2o_2023["AtmosLayer"] = df_n2o_2023["AtmosLayer"].str.replace("Lower Middle Stratosphere", "Theta 450 - 550 K", case = False) 
df_n2o_2023["AtmosLayer"] = df_n2o_2023["AtmosLayer"].str.replace("Middle Stratosphere", "Theta 550 - 800 K", case = False) 
df_n2o_2023["AtmosLayer"] = df_n2o_2023["AtmosLayer"].str.replace("Upper Stratosphere", "Theta > 800 K", case = False) 
df_n2o_2023["AtmosLayer"] = df_n2o_2023["AtmosLayer"].str.replace("Lower Stratosphere", "Theta 380 - 450 K ", case = False) 
df_n2o_2023["AtmosLayer"] = df_n2o_2023["AtmosLayer"].str.replace("Troposphere/Lowermost Stratosphere", "Theta <380 K", case = False) 



#seaborn.set(font_scale=1.5, style="whitegrid")
# g = seaborn.relplot( x=" N2O(ppb)", y="Altitude (km)", kind='scatter',
#         hue = 'Date', style = 'AtmosLayer',   palette = 'colorblind', row = 'Location',  row_order = (['Boulder']), 
#         legend=True, data=df_n2o_2023, facet_kws={'sharey': False, 'sharex': True})




#calculate H2O mass 
df_w0['Altitude (km)'] = pd.to_numeric(df_w0['Altitude (km)'], errors='coerce').fillna(0)
df_w0[['AtmosLayer', 'StratTotal', 'AltBand']] = df_w0.apply(lambda x: pd.Series( StratTrop( x['Theta_K'], x['Altitude (km)'], x['Tropopause'])), axis=1) #df_w0(lambda x: StratTrop(x['Theta [K]'], x['Altitude (km)'], x['Tropopause']), axis=1)
df_w0['LS Theta Level'] = df_w0.apply(lambda x:  LSTheta( x['Theta_K'],x['Altitude (km)'], x['Tropopause']), axis=1) 
df_w0['Hemisphere']  = df_w0.apply(lambda x: defHem(x['Location']), axis=1) 
df_w0['H2O Mg m^-2'] = df_w0.apply(lambda x: H2O_massCalc(x['Press (hPa)'], x['Tcorr_degC'], x['H2O_ppmv']), axis=1) #Mg 1E3 Kg
df_w0 = df_w0[df_w0['Altitude (km)'] > 1]

#set wind for 50 hPa only...

df_cr_wind = df_w0[df_w0['Location'] == 'SanJose']
df_cr_wind = df_cr_wind.filter(['DaysSinceHT', 'Press [hPa]', 'Ugeo', 'Vgeo', 'AtmosLayer'])
df_cr_wind = df_cr_wind[df_cr_wind['AtmosLayer'] != 'Lower Stratosphere']
df_cr_wind = df_cr_wind[df_cr_wind['AtmosLayer'] != 'Lowermost Stratosphere']
df_cr_wind = df_cr_wind[df_cr_wind['AtmosLayer'] != 'Upper Troposphere']
df_cr_wind = df_cr_wind[df_cr_wind['AtmosLayer'] != 'Other']
df_cr_wind  = df_cr_wind [df_cr_wind ['DaysSinceHT'] > -300]
df_cr_wind  = df_cr_wind [df_cr_wind ['Press [hPa]'] > 45]
df_cr_wind  = df_cr_wind [df_cr_wind ['Press [hPa]'] < 55]
df_cr_wind_f = df_cr_wind.groupby(['DaysSinceHT'], as_index=False).mean(numeric_only=True)
df_cr_wind_f[['WindSpeed', 'WindDirection']] = df_cr_wind_f.apply(lambda x: pd.Series( UV2WSWD(x['Ugeo'], x['Vgeo'])), axis = 1)


df_w0_t1 = df_w0[df_w0['DaysSinceHT'] > 630]
df_w0_t1 = df_w0_t1[df_w0_t1['DaysSinceHT'] < 750]


df_w0_s = df_w0.groupby(['DaysSinceHT', 'Location', 'AtmosLayer'], as_index=False).sum()
df_w0_s = df_w0_s[df_w0_s['AtmosLayer'] != 'Lower Troposphere']

df_w_all = df_w0
df_w_all = df_w_all[df_w_all['DaysSinceHT'] < 0]
df_w0 = df_w0[df_w0['DaysSinceHT'] > -6600] #was 2500
df_w0 = df_w0[df_w0['DaysSinceHT'] < 1500]
df_w0_Lauder = df_w0[df_w0['Location'] == 'Lauder']
df_w0_Boulder = df_w0[df_w0['Location'] == 'Boulder']
df_w0["Location"] = df_w0["Location"].str.replace("Barrow", "Utqiagvik", case = False) 
df_w0["Location"] = df_w0["Location"].str.replace("ScottBase", "Antarctica", case = False) 



#calculate anomaly based on MLS and add that to df_w0
# Convert the 'Launch' column to datetime objects to extract the month
df_w0['Launch_Date'] = pd.to_datetime(df_w0['Launch'])
df_w0['Month'] = df_w0['Launch_Date'].dt.month

# --- 3. Process df_MLS_f: Create 'AtmosLayer' column based on pressure ranges --

# Define locations that will use the station climatology
climatology_locations = ['Lauder', 'Boulder', 'SanJose']
#climatology_locations = []
climatology_end_date = pd.to_datetime('2022/01/01')

# Filter df_w0 to get data for the climatology
df_climatology = df_w0[
    (df_w0['Location'].isin(climatology_locations)) & 
    (df_w0['Launch_Date'] < climatology_end_date)
]

# Calculate the mean H2O for the climatology
df_climatology = df_climatology.filter(['Location', 'AtmosLayer', 'Month', 'Press (hPa)', 'H2O_ppmv'])
station_climatology = df_climatology.groupby(['Location', 'AtmosLayer', 'Month'])['H2O_ppmv'].median(numeric_only=True).reset_index()
station_climatology.rename(columns={'H2O_ppmv': 'Climatology'}, inplace=True)

# --- 4. Define Pressure Ranges for AtmosLayer in df_MLS_f ---

# Get pressure ranges from df_w0 (filtered to the desired layers)
atmospheric_layers = ['Lower Stratosphere', 'Lower Middle Stratosphere', 'Middle Stratosphere']
df_w0_filtered_layers = df_w0[df_w0['AtmosLayer'].isin(atmospheric_layers)]
pressure_ranges = df_w0_filtered_layers.groupby(['Location', 'AtmosLayer'])['Press (hPa)'].agg(['min', 'max']).reset_index()

def assign_atmos_layer(row):
    location_ranges = pressure_ranges[pressure_ranges['Location'] == row['Location']]
    
    for _, range_row in location_ranges.iterrows():
        min_p = range_row['min']
        max_p = range_row['max']
        if min_p <= row['Pressure'] <= max_p:
            return range_row['AtmosLayer']
    return np.nan

df_MLS_f['AtmosLayer'] = df_MLS_f.apply(assign_atmos_layer, axis=1)
df_MLS_ff = df_MLS_f.groupby(['Location', 'Month', 'AtmosLayer'], as_index=False).mean(numeric_only=True).reset_index()
# --- 5. Merge DataFrames and Calculate Anomaly ---

#remove one failed flight (with faulty potential temperature Reunion 2023/06/16)
df_w0_f = df_w0[df_w0['Launch'] != '2023/06/16']
df_w0_f = df_w0_f[df_w0_f['Launch'] != '2024/09/16']
# Merge df_w0 with the calculated climatology data
df_w0_f = pd.merge(df_w0_f, station_climatology, on=['Location', 'AtmosLayer', 'Month'], how='left')

# Merge df_w0 (now with climatology) with df_MLS_f
df_w0_merged = pd.merge(df_w0_f, df_MLS_ff, on=['Location', 'Month', 'AtmosLayer'], how='left', suffixes=('_w0', '_MLS'))

# Calculate the H2O Anomaly based on location
df_w0_merged['H2O_Anomaly'] = np.nan
df_w0_merged['H2O_Anomaly'] = df_w0_merged.apply(
    lambda row: row['H2O Mg m^-2'] - row['Climatology'] if row['Location'] in climatology_locations else row['H2O Mg m^-2'] - row['H2O (ppmv)'],
    axis=1
)



df_w0_merged = df_w0_merged[df_w0_merged["Location"] != "Utqiagvik"]
df_w0_merged = df_w0_merged[df_w0_merged["Location"] != "Antarctica"]


indexRSfailure = df_w0[ (df_w0['Altitude (km)'] == 11.5) & (df_w0['Launch'] == '2023/06/16') ].index
df_w0.drop(indexRSfailure , inplace=True)

w0_table = df_w0.groupby(['AtmosLayer', 'Location', 'DaysSinceHT'])['H2O Mg m^-2'].agg(['mean', 'count', 'std'])





#Manuscript Figure 2 
x_max = 852
xticklabs2 = ['A', 'M', 'J','J', 'A', 'S','O','N','D', "2022", 'F', 'M', 'A', 'M','J','J', 'A', 'S', 'O', 'N', 'D', "2023", 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D', "2024", 'F', 'M', 'A', 'M']
xticks2 = xticks1

df_w0_merged[df_w0_merged['DaysSinceHT'] > 1005]= np.NaN
g = seaborn.relplot(x="DaysSinceHT", y="H2O_Anomaly", kind='line', marker = '.', orient='x', linestyle = '-',
        row = 'AtmosLayer', row_order = ['Middle Stratosphere', 'Lower Middle Stratosphere', 'Lower Stratosphere' ], palette = palette_b, hue = 'Location',  hue_order = ([  'Boulder','Lauder', 'Reunion', 'SanJose', 'Hilo']), 
        legend=False, data=df_w0_merged,   facet_kws={'sharey': False, 'sharex': True})

#figure 2a
a = g.axes.flatten()
a[0].axvline(x=837, color = 'black', linestyle = '--') #test
a[0].axvline(x=15, color = 'black', linestyle = '--') #test
#a[0].axvline(x=144, color = 'black', linestyle = '--') #test
a[0].set_xlim([-300, x_max])
a[0].set_ylim([-1, 12])
a[0].set(xscale='linear', yscale='linear')
a[0].set_title(r"${\Theta}$ 550 - 800 K")
a[0].set_ylabel('Water Vapor \n Anomaly (ppmv)')#(r"H2O (mg kg-1)")
a[0].set_xticks(xticks1)
a[0].tick_params(axis='y', which='both', direction='out', length=4, left=True)
a[0].tick_params(axis='x', which='major', direction='out', length=4, bottom=True)

year_indices = [i for i, label in enumerate(xticklabs2) if "202" in label]
year_xticks = [xticks2[i] for i in year_indices]
# Draw thick vertical lines for the years
for year_loc in year_xticks:
    a[0].axvline(x=year_loc, color='lightgray', linestyle='-', linewidth=2.0, zorder=0)
    
# #add in data for Reunion
ax2 = a[0].twinx()
df_w0_R = df_w0[df_w0['Location'] == 'Reunion']
df_w0_R_ms = df_w0_R[df_w0_R['AtmosLayer'] == 'Middle Stratosphere']
g2 = seaborn.lineplot(data = df_w0_R_ms, x="DaysSinceHT", y="H2O Mg m^-2", dashes = True,  #orient='y', 
                      color = '#8c564b', ax=ax2, legend=False)
ax2.set_xlim([-300, x_max])
ax2.set(xscale='linear', yscale='log')
ax2.set_ylim([1, 100]) #-10 to 120
ax2.set_ylabel(("Reunion Full Scale \n  Anomaly (ppmv)"), color = '#8c564b') #r"Reunion H2O (mg kg-1)"
ax2.spines['right'].set_color('#8c564b')
ax2.tick_params(axis='y', colors='#8c564b')
ax2.set_xticks(xticks1)

ax2.set_xlabel('')

#figure 2b
a[1].axvline(x=837, color = 'black', linestyle = '--') #test
a[1].axvline(x=15, color = 'black', linestyle = '--') #test
a[1].set_xlim([-300, x_max])
a[1].set_title(r"${\Theta}$ 450 - 550 K")
a[1].set_ylim([-1, 2])
a[1].set_ylabel('Water Vapor \n Anomaly (ppmv)') #(r"H2O (mg kg-1)")
a[1].set(xscale='linear', yscale='linear')
a[1].set_xticks(xticks1)
a[1].tick_params(axis='y', which='both', direction='out', length=4, left=True)
a[1].tick_params(axis='x', which='major', direction='out', length=4, bottom=True)
a[1].spines['right'].set_visible(True)
a[1].spines['top'].set_visible(True)

for year_loc in year_xticks:
    a[1].axvline(x=year_loc, color='lightgray', linestyle='-', linewidth=2.0, zorder=0)

#figure 2c    
a[2].axvline(x=837, color = 'black', linestyle = '--') #test
a[2].axvline(x=15, color = 'black', linestyle = '--') #test
a[2].set_xlim([-300, x_max])
a[2].set_ylim([-1, 2])
a[2].set_title(r"${\Theta}$ 380 - 450 K")
a[2].set_xticks(xticks1)
a[2].set_xlabel('Date')
a[2].set_xticklabels(xticklabs2, rotation = 45, ha="right")
a[2].get_xticklabels()[b2Ind1].set_color('blue') 
a[2].get_xticklabels()[b2Ind2].set_color('blue')
a[2].get_xticklabels()[b2Ind3].set_color('blue')
a[2].set_ylabel('Water Vapor \n Anomaly (ppmv)') #(r"H2O (${\mu}$ g kg-1)")
a[2].tick_params(axis='y', which='both', direction='out', length=4, left=True)
a[2].tick_params(axis='x', which='major', direction='out', length=4, bottom=True)
a[2].spines['right'].set_visible(True)
a[2].spines['top'].set_visible(True)

for year_loc in year_xticks:
    a[2].axvline(x=year_loc, color='lightgray', linestyle='-', linewidth=2.0, zorder=0)





#remove dates before 2022/01/01
df_w0 = df_w0[df_w0['DaysSinceHT'] > -6500]
df_a0 = df_a0[df_a0['DaysSinceHT'] > -1200]
#filter df_w0 and df_a0 and merge for df
df_w0['Property'] = df_w0['H2O_ppmv']
df_w0 = df_w0.filter(['Location', 'Launch', 'Launch_Latitude', 'Altitude (km)', 'AtmosLayer', 'AltBand','LS Theta Level', 'Theta_K', 'Press (hPa)', 'Tcorr_degC', 'O3_ppmv', 'Ugeo', 'Vgeo', 'Tropopause', 'DaysSinceHT', 'Property', 'Measurement', 'H2O Mg m^-2', 'H2O_ppmv'])
df_w2 = df_w0.filter(['Location', 'Launch', 'Launch_Latitude', 'Press (hPa)', 'Property', 'Measurement'])
df_w2["Launch"] = df_w2["Launch"].str.replace("2022/03/24", "2022-03-24", case = False) 
df_w2["Launch"] = df_w2["Launch"].str.replace("2022/03/31", "2022-03-31", case = False) 
df_w2["Launch"] = df_w2["Launch"].str.replace("2022/04/09", "2022-04-09", case = False) 
df_w2["Launch"] = df_w2["Launch"].str.replace("2022/05/04", "2022-05-04", case = False) 
df_w2["Launch"] = df_w2["Launch"].str.replace("2022/05/25", "2022-05-25", case = False) 
df_w2["Launch"] = df_w2["Launch"].str.replace("2022/06/01", "2022-06-01", case = False) 
df_w2["Launch"] = df_w2["Launch"].str.replace("2022/10/11", "2022-10-11", case = False) 
df_w2["Launch"] = df_w2["Launch"].str.replace("2022/11/14", "2022-11-14", case = False) 
df_w2["Launch"] = df_w2["Launch"].str.replace("2022/11/18", "2022-11-18", case = False) 
df_w2["Launch"] = df_w2["Launch"].str.replace("2022/11/21", "2022-11-21", case = False) 
df_w2["Launch"] = df_w2["Launch"].str.replace("2023/03/03", "2023-03-03", case = False) 
df_w2["Launch"] = df_w2["Launch"].str.replace("2023/03/15", "2023-03-15", case = False) 
df_w2["Launch"] = df_w2["Launch"].str.replace("2023/03/17", "2023-03-17", case = False) 



#calculate H2SO4 mass 
df_a0[(df_a0['Location'] == 'Hilo') & (df_a0['Date'] == '2024-01-24') & (df_a0['Altitude (km)'] > 15)] = np.NaN #poor data transmission (only a few data points) above 15 km. No way to get accurate mean or QA data
df_a0_merge = df_a0.filter(['Location', 'Date', 'Altitude (km)', 'Surface Area  (#µm^2 cm^{-3})','Effective Radius (nm)', 'Volume  (#µm^3 cm^{-3})', 'Measurement', 'DaysSinceHT', 'DateTime', 'Launch_Latitude', 'Extinction WV532 (km-1)'])

df1NZ_POPS_cat = df1NZ_POPS.filter(['Location', 'Date', 'Altitude (km)', 'Surface Area  (#µm^2 cm^{-3})','Effective Radius (nm)', 'Volume  (#µm^3 cm^{-3})', 'Measurement', 'DaysSinceHT', 'DateTime', 'Launch_Latitude', 'Extinction WV532 (km-1)'])
df_a0_merge = pd.concat([df_a0_merge, df1NZ_POPS_cat], ignore_index=True, axis=0)
df_a0["Location"] = df_a0["Location"].str.replace("ScottBase", "Antarctica", case = False) 
df_a3 = pd.merge(df_w0, df_a0_merge, how='left', on=['Location','DaysSinceHT', 'Altitude (km)'])
df_a3[['AtmosLayer', 'StratTotal', 'AltBand']] = df_a3.apply(lambda x: pd.Series( StratTrop( x['Theta_K'], x['Altitude (km)'], x['Tropopause'])), axis=1) 
df_a3['LS Theta Level'] = df_a3.apply(lambda x:  LSTheta( x['Theta_K'],x['Altitude (km)'], x['Tropopause']), axis=1) 
df_a3['Hemisphere']  = df_a3.apply(lambda x: defHem(x['Location']), axis=1) 
df_a3['H2SO4 Mg m^-2'] = df_a3.apply(lambda x: H2SO4_massCalc(x['Press (hPa)'], x['Tcorr_degC'], x['Volume  (#µm^3 cm^{-3})']), axis=1) #Mg 1E3 Kg

df_a3['Extinction (km-1)'] = df_a3['Extinction WV532 (km-1)']/1000
df_HT = df_a3
df_HT=df_HT[df_HT['DaysSinceHT'] > 300]
df_HT=df_HT[df_HT['Altitude (km)'] > 13]
df_HT=df_HT[df_HT['Location'] != 'Boulder']
df_HT=df_HT[df_HT['Altitude (km)'] != 'Utqiagvik']
df_HT.dropna(inplace=True)
g = seaborn. lmplot(data = df_HT, x='Extinction (km-1)', y='H2SO4 Mg m^-2')
a = g.axes.flatten()
a[0].set_ylabel(r"Aerosol (${\mu}$g kg$^{-1}$)")
g = seaborn. lmplot(data = df_HT, x='Extinction (km-1)', y='H2SO4 Mg m^-2', hue='Location', hue_order = ['Hilo', 'Lauder', 'Reunion'])
a = g.axes.flatten()
a[0].set_ylabel(r"Aerosol (${\mu}$g kg$^{-1}$)")




df_a3_t1 = df_a3[df_a3['DaysSinceHT'] > 550]
df_a3_t1 = df_a3_t1[df_a3_t1['DaysSinceHT'] < 720]
df_a3_L = df_a3[df_a3['Location'] == 'Lauder']
df_a3_R = df_a3[df_a3['Location'] == 'Reunion']


a3_table = df_a3.groupby(['AtmosLayer', 'Location', 'DaysSinceHT'])['H2SO4 Mg m^-2'].agg(['mean', 'count', 'std'])
df_a4 = df_a3.groupby(['Location', 'StratTotal', 'DaysSinceHT'], as_index = False).sum(numeric_only=True)


indexRSfailure = df_a3[ (df_a3['Altitude (km)'] == 11.5) & (df_a3['Launch'] == '2023/06/16') ].index
df_a3.drop(indexRSfailure , inplace=True)
x_max = 852

#Manuscript Figure 3
g = seaborn.relplot(x="DaysSinceHT", y="H2SO4 Mg m^-2", kind='line', orient='x', marker = '.', 
        row = 'AtmosLayer', row_order = ['Middle Stratosphere', 'Lower Middle Stratosphere', 'Lower Stratosphere'], 
        palette = palette_b, hue = 'Location',  hue_order = ([ 'Boulder', 'Lauder','Hilo', 'Reunion']), 
        legend=False, data=df_a3,  facet_kws={'sharey': False, 'sharex': True})

#Figure 3a
a = g.axes.flatten()
a[0].axvline(x=837, color = 'black', linestyle = '--') #test
a[0].axvline(x=15, color = 'black', linestyle = '--') #test
a[0].set(xscale='linear', yscale='linear')
a[0].set_xlim([-300, x_max])
a[0].set_yticks([0, 10, 20, 30, 40])
a[0].set_ylim([0, 40])
a[0].set_xticks(xticks1)
a[0].set_title(r"${\Theta}$ 550 - 800 K")
a[0].set_ylabel("Aerosol (${\mu}$g kg$^{-1}$)")
a[0].tick_params(axis='y', which='both', direction='out', length=4, left=True)
a[0].tick_params(axis='x', which='major', direction='out', length=4, bottom=True)
a[0].spines['right'].set_visible(True)
a[0].spines['top'].set_visible(True)

year_indices = [i for i, label in enumerate(xticklabs2) if "202" in label]
year_xticks = [xticks2[i] for i in year_indices]
# Draw thick vertical lines for the years
for year_loc in year_xticks:
    a[0].axvline(x=year_loc, color='lightgray', linestyle='-', linewidth=2.0, zorder=0)
    
# #add in data for Reunion
ax2 = a[0].twinx()
df_a3_R = df_a3[df_a3['Location'] == 'Reunion']
df_a3_R_ms = df_a3_R[df_a3_R['AtmosLayer'] == 'Middle Stratosphere']
g2 = seaborn.lineplot(data = df_a3_R_ms, x="DaysSinceHT", y="H2SO4 Mg m^-2", dashes = True,  #orient='y', 
                      color = '#8c564b', ax=ax2, legend=False)
#ax2.set_ylim([0, 400])
ax2.set_xlim([-300, x_max])
ax2.set(xscale='linear', yscale='log')
ax2.set_ylim([1, 1000]) #-10 to 120
#ax2.set_yticklabel(['0', '25', '50', '100', '300'])
ax2.set_ylabel(("Reunion \n Full Scale (${\mu}$ g kg$^{-1}$)"), color = '#8c564b')
ax2.spines['right'].set_color('#8c564b')
ax2.tick_params(axis='y', colors='#8c564b')
ax2.set_xticks(xticks1)
ax2.set_xlabel('')

#Figure 3b
a[1].axvline(x=15, color = 'black', linestyle = '--') #test
a[1].axvline(x=837, color = 'black', linestyle = '--') #test
a[1].set_yticks([0, 6,  12,  18])
a[1].set_ylim([0, 18])
a[1].set_xlim([-300, x_max])
a[1].set_xticks(xticks1)
a[1].set_ylabel(r"Aerosol (${\mu}$g kg$^{-1}$)")
a[1].set_title(r"${\Theta}$ 450 - 550 K")
a[1].tick_params(axis='y', which='both', direction='out', length=4, left=True)
a[1].tick_params(axis='x', which='major', direction='out', length=4, bottom=True)
a[1].spines['right'].set_visible(True)
a[1].spines['top'].set_visible(True)

for year_loc in year_xticks:
    a[1].axvline(x=year_loc, color='lightgray', linestyle='-', linewidth=2.0, zorder=0)

    #Figure 3c   
a[2].axvline(x=837, color = 'black', linestyle = '--') #test
a[2].axvline(x=15, color = 'black', linestyle = '--') #test
#a[2].axvline(x=144, color = 'black', linestyle = '--') #test
a[2].set_xlim([-300, x_max])
a[2].set_yticks([0, 2, 4, 6])
a[2].set_ylim([0, 6])
a[2].set_title(r"${\Theta}$ 380 - 450 K")
a[2].set_ylabel(r"Aerosol (${\mu}$g kg$^{-1}$)")
a[2].set_xlabel('Date')
a[2].tick_params(axis='y', which='both', direction='out', length=4, left=True)
a[2].tick_params(axis='x', which='major', direction='out', length=4, bottom=True)
a[2].spines['right'].set_visible(True)
a[2].spines['top'].set_visible(True)
#a[2].set_xticklabels(['2021-06-15', '2022-01-01', '2022-07-20', '2023-02-05', '2023-08-24','2024-03-11','2024-09-11'], rotation = 45, ha="right")
a[2].set_xticks(xticks1)
a[2].set_xticklabels(xticklabs2, rotation = 45, ha="right")
a[2].get_xticklabels()[b2Ind1].set_color('blue') 
a[2].get_xticklabels()[b2Ind2].set_color('blue')
a[2].get_xticklabels()[b2Ind3].set_color('blue')
for year_loc in year_xticks:
    a[2].axvline(x=year_loc, color='lightgray', linestyle='-', linewidth=2.0, zorder=0)


path = '/Users/asher/Documents/AnalysesInProgress/GloSSAC/'

os.chdir(path)
filelist = glob.glob('*')
GloAOD_df_f = pd.DataFrame()
GloSSAC_AOD_trop_f = pd.DataFrame()


Wavelengths = [2,3]
for glo_choice in Wavelengths:
    for file in filelist:
        
        SD = pd.DataFrame()
        fn = file
        ds = nc.Dataset(fn, "r")
        print(ds.variables)
        WL = glo_choice #choose wavelength 3 is 1020 2 is 520
        Lat_min = 14; Lat_max = 17
        Lat_min = 12; Lat_max = 20
        Alt_min = 33; Alt_max = 40 #29 #40 15 km to 20 km  (start at 33 and it is 17 km to 20 km)
        
        Glo2000 =  ds['Glossac_Aerosol_Extinction_Coefficient'][257,:,:,WL] #units km-1 (time, lat, alt, wavelength_glossac)
        Glo2023 =  ds['Glossac_Aerosol_Extinction_Coefficient'][533,:,:,WL] #units km-1 (time, lat, alt, wavelength_glossac)
        Glo2022_04 =  ds['Glossac_Aerosol_Extinction_Coefficient'][517,:,:,WL] #units km-1 (time, lat, alt, wavelength_glossac)
        GloClean = ds['Stratospheric_Background'][7,:,:,WL]
        GloCleanTropics = np.mean(np.mean(ds['Stratospheric_Background'][:,Lat_min:Lat_max, Alt_min:Alt_max,WL], axis=0),axis=0)
        #GloExt = ds['Glossac_Aerosol_Extinction_Coefficient'][:,17,29:40,WL] #units km-1 (time, lat, alt, wavelength_glossac) 29:40 is 15- 20 km
        GloExt = np.mean(ds['Glossac_Aerosol_Extinction_Coefficient'][:,Lat_min:Lat_max,Alt_min:Alt_max,WL], axis=1)
        GloAOD = np.mean(ds['Glossac_Aerosol_Optical_Depth'][:,:,WL], axis = 1)
        GloWL = ds['wavelengths_glossac'][glo_choice]
        lat = ds['lat'][:] # unit degrees 17 is 7.5 N
        alt = ds['alt'][:] #unit km 0-40 0.5 km increments
        time = ds['time'][:] #unit Year, 540 YYYYMM = n timeseries lauder 

        ds.close()
        
        Lat_Lauder = lat[17]
        
        
        GloSSAC_2000_df = pd.DataFrame(Glo2000)
        GloSSAC_Clean_df = pd.DataFrame(GloClean)
        GloSSAC_Clean_Tropics_df = pd.DataFrame(GloCleanTropics)
        GloSSAC_2023_df = pd.DataFrame(Glo2023)
        GloSSAC_2022_04_df = pd.DataFrame(Glo2022_04)
        GloSSAC_Enhancement1_df = GloSSAC_2023_df/GloSSAC_2000_df
        GloSSAC_Enhancement_df = GloSSAC_2023_df/GloSSAC_Clean_df
        GloSSAC_2000_df.columns = alt
        GloSSAC_2023_df.columns = alt
        GloSSAC_Clean_df.columns = alt
        GloSSAC_Enhancement_df.columns = alt
        GloSSAC_Enhancement1_df.columns = alt
        GloSSAC_2022_04_df.columns = alt
        #GloSSAC_2000_df['Latitude'] = lat
        #GloSSAC_2023_df['Latitude'] = lat
        
        GloSSAC_df = pd.DataFrame(GloExt)
        GloSSAC_df.columns = alt[Alt_min:Alt_max]
        GloSSAC_df['YYYYMM'] = pd.DataFrame(time)
        GloSSAC_df['YYYYMM_str'] =  GloSSAC_df['YYYYMM'].apply(str)
        GloSSAC_df['Year'] =  GloSSAC_df['YYYYMM_str'].str.slice(0, 4).apply(int)
        GloSSAC_df['Month'] =  GloSSAC_df['YYYYMM_str'].str.slice(4, 6).apply(int)
        GloSSAC_df['Date'] = GloSSAC_df['Year'] + GloSSAC_df['Month']/12
        
        GloAOD_df = pd.DataFrame(GloAOD)
        GloAOD_df['YYYYMM'] = pd.DataFrame(time)
        GloAOD_df['YYYYMM_str'] =  GloAOD_df['YYYYMM'].apply(str)
        GloAOD_df['Year'] =  GloAOD_df['YYYYMM_str'].str.slice(0, 4).apply(int)
        GloAOD_df['Month'] =  GloAOD_df['YYYYMM_str'].str.slice(4, 6).apply(int)
        GloAOD_df['Date'] = GloAOD_df['Year'] + GloAOD_df['Month']/12

        
        GloSSAC_df = GloSSAC_df.filter([15.0, 15.5, 16.0, 16.5, 17.0, 17.5, 18.0, 18.5, 19.0,19.5, 20.0, 'Date'])
        GloSSAC_df = pd.melt(GloSSAC_df, id_vars=['Date'],  var_name = 'Altitude (km)', value_name = 'Aerosol Extinction')
        GloSSAC_df['Altitude (km)'] = pd.to_numeric( GloSSAC_df['Altitude (km)'], errors='coerce').fillna(0)
        #GloSSAC_df['Aerosol Extinction'] = pd.to_numeric( GloSSAC_df['Aerosol Extinction'], errors='coerce').fillna(0)
        GloSSAC_df.dropna(inplace=True)
        GloSSAC_AOD_trop = GloSSAC_df.groupby(['Date'],as_index=False).sum(numeric_only=True)
        GloSSAC_AOD_trop['GloSSAC Wavelength'] = GloWL
        GloAOD_df ['GloSSAC Wavelength'] = GloWL
        GloSSAC_AOD_trop ['Enhancement Factor']= GloSSAC_AOD_trop['Aerosol Extinction']/GloCleanTropics.sum()
        
        GloSSAC_AOD_trop = GloSSAC_AOD_trop[GloSSAC_AOD_trop['Date'] > 1998]
        GloAOD_df = GloAOD_df[GloAOD_df['Date'] > 1998]
        
        GloSSAC_AOD_trop_f = pd.concat([GloSSAC_AOD_trop_f, GloSSAC_AOD_trop], axis = 0, ignore_index=True)
        GloAOD_df_f = pd.concat([GloAOD_df_f,  GloAOD_df], axis = 0, ignore_index=True)


GloSSAC_AOD_trop_f['DayssinceHT'] = GloSSAC_AOD_trop_f['Date'].apply(calculate_days_since_ht)

palette_c = {525: "darkorange",
             1020: "firebrick"}


xticks1 = [ -274, -244, -213, -183, -152, -121, -91, -60, -30, 1, 31, 60, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365, 396, 424, 455,485, 516, 546, 577, 608, 638, 669, 700, 731, 760, 791, 821, 852, 882, 913, 944, 974, 1005, 1035, 1066, 1097]
xticklabs1a = [ 'A', 'M', 'J','J', 'A', 'S','O','N','D', '2022', 'F', 'M', 'A', 'M','J','J', 'A', 'S', 'O', 'N', 'D', '2023', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D', '2024', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D', '2025']
xticklabs1b = [ '', '', '','', '', '','','','', "'22", '', '', '', '','','', '', '', '', '', '', "'23", '', '', '', '', '', '', '', '', '', '', '', "'24", '', '', '', '', '', '', '', '', '', '', '', "'25"]

#Manuscript Figure 5c
seaborn.set(font_scale=1.5, style="whitegrid")
g = seaborn.relplot(x="DayssinceHT", y="Aerosol Extinction", kind='line',  orient='x', 
        hue = 'GloSSAC Wavelength', hue_order = [1020], style = 'GloSSAC Wavelength',  palette = palette_c,
        legend=False, data= GloSSAC_AOD_trop_f, facet_kws={'sharey': False, 'sharex': True})
a = g.axes.flatten()
a[0].set(ylabel=r"GloSSAC AOD ($\lambda$ = 525, 1020)")
a[0].set_xlim([-300, 1100])
a[0].set_ylim([0.001, 0.005])
a[0].set_yticks([ 0.001, 0.002, 0.003, 0.004, 0.005])
a[0].set_xticks(xticks1)
a[0].set_xticklabels(xticklabs1a, rotation = 45, ha="right")
a[0].set(title = f"20 S - 20 N, {alt[Alt_min]} - {alt[Alt_max-1]} km ")
a[0].axvline(x=638, color='blue', linestyle='--')
a[0].tick_params(axis='y', which='both', direction='out', length=4, left=True)
a[0].tick_params(axis='x', which='both', direction='out', length=4, left=True)
#a[0].minorticks_on()


seaborn.set(font_scale=1.5, style="ticks")
inset_ax = g.fig.add_axes([0.13, 0.65, 0.3, 0.2])
seaborn.lineplot(x="DayssinceHT", y="Enhancement Factor",  
        hue = 'GloSSAC Wavelength', style = 'GloSSAC Wavelength',  palette = palette_c, 
        legend=False, data= GloSSAC_AOD_trop_f, ax = inset_ax, zorder=5)

inset_ax.axvline(x=638, color='blue', linestyle='--')
inset_ax.axvline(x=15, color = 'black', linestyle = '--') #test\
inset_ax.axvline(x=837, color = 'black', linestyle = '--') #test\
inset_ax.plot([15,15], [0.0005, 0.0032], color='black', linestyle = '--')
inset_ax.set_xlim([-300, 1100])
inset_ax.set_xticks(xticks1)
inset_ax.set_xticklabels(xticklabs1b, rotation = 45, ha="right")
inset_ax.set_xlabel('')
inset_ax.set_ylabel('EF', fontsize=11)
inset_ax.set_title('Enhancement Factor (EF)', fontsize=12)
#inset_ax.minorticks_on()
inset_ax.tick_params(labelsize=11)


xticks1 = [ -274, -244, -213, -183, -152, -121, -91, -60, -30, 1, 31, 60, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365, 396, 424, 455,485, 516, 546, 577, 608, 638, 669, 700, 731, 760, 791, 821, 852, 882, 913, 944, 974]
xticklabs1 = [ 'Apr', 'May', 'Jun','Jul', 'Aug', 'Sep','Oct','Nov','Dec', '2022', 'Feb', 'Mar', 'Apr', 'May','Jun','Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec', '2023', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec', '2024', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep']
xticklabs2 = [ '', 'May', '','Jul', '', 'Sep','','Nov','', '2022', '', 'Mar', '', 'May','','Jul', '', 'Sep', '', 'Nov', '', '2023', '', 'Mar', '', 'May', '', 'Jul', '', 'Sep', '', 'Nov', '', '2024', '', 'Mar', '', 'May', '', 'Jul', '', 'Sep']

xticks1a = [ -274, -244, -213, -183, -152, -121, -91, -60, -30, 1, 31, 60, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365, 396, 424, 455,485, 516, 546, 577, 608, 638, 669, 700, 731, 760, 791, 821, 852, 882, 913, 944, 974, 1005, 1035, 1066, 1097]
xticklabs1a = [ 'A', 'M', 'J','J', 'A', 'S','O','N','D', '2022', 'F', 'M', 'A', 'M','J','J', 'A', 'S', 'O', 'N', 'D', '2023', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D', '2024', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D', '2025']



file3 = '/Users/asher/Documents/CurrentDocs/oni.csv'
ENSO34 = pd.read_csv(file3,sep=',', dtype=None, engine='python')
ENSO34.columns = ['Date', 'Index']
ENSO34['DaysSinceHT'] = ENSO34.apply(lambda x: D2D(x['Date']), axis=1)
ENSO34 = ENSO34[ENSO34['Index'] != -9999]


# Find the x-locations for the years
year_indices = [i for i, label in enumerate(xticklabs1) if "202" in label]
year_xticks = [xticks1a[i] for i in year_indices]

# Draw thick vertical lines for the years
for year_loc in year_xticks:
    a[0].axvline(x=year_loc, color='lightgray', linestyle='-', linewidth=2.0, zorder=0)

a[0].plot([15,15], [0.0005, 0.0032], color='black', linestyle = '--')
a[0].axvline(x=837, color = 'black', linestyle = '--') #test\
a[0].set_xlim([-300, 1100])


a[0].set_xticklabels(xticklabs1a, rotation = 45, ha="right")
a[0].get_xticklabels()[9].set_color('blue') 
a[0].get_xticklabels()[21].set_color('blue')
a[0].get_xticklabels()[33].set_color('blue')
a[0].get_xticklabels()[45].set_color('blue')
a[0].set_xlabel('Date')


seaborn.set(font_scale=1.5, style="whitegrid")
ax2 = a[0].twinx()
g = seaborn.lineplot(x="DaysSinceHT", y="Index",  color = 'black',  linewidth=3, # orient='x', color = 'lightsteelblue', 
        legend=False, data=ENSO34, ax=ax2)

ax2.axvline(x=837, color = 'black', linestyle = '--') #test\
ax2.set_xlim([-300, 974])
ax2.set_xlim([-300, 1100])
ax2.set_ylim([-2, 2])
ax2.set_yticks([-2, -1, 0, 1, 2])
ax2.set_xlabel('')
ax2.set_xlabel('Date')
ax2.set_ylabel('Ocean Nino Index')


xticks1b = [-6209, -5844, -5479, -5114, -4748, -4383, -4018, -3653, -3287, -2922, -2557, -2192, -1826, -1461, -1096, -731, -365, 0, 365, 730, 1096]
xticklabs1b = ['2005', '2006', '2007', '2008', '2009', '2010', '2011', '2012', '2013', '2014', '2015', '2016', '2017', '2018', '2019', '2020', '2021', '2022', '2023', '2024', '2025']



# seaborn.set(font_scale=1.5, style="whitegrid")
# g = seaborn.relplot(x="DayssinceHT", y="Aerosol Extinction", kind='line',  orient='x', 
#         hue = 'GloSSAC Wavelength', style = 'GloSSAC Wavelength',  palette = palette_c,
#         legend=False, data= GloSSAC_AOD_trop_f, facet_kws={'sharey': False, 'sharex': True})
# a = g.axes.flatten()
# a[0].set(ylabel=r"GloSSAC AOD ($\lambda$ = 525, 1020)")
# a[0].set_xlim([-6300, 1100])
# a[0].set_xticks(xticks1b)
# a[0].set_xticklabels(xticklabs1b, rotation = 45, ha="right")
# a[0].set(title = f"20 S - 20 N, {alt[Alt_min]} - {alt[Alt_max-1]} km ")
# a[0].axvline(x=638, color='blue', linestyle='--')
# a[0].tick_params(axis='y', which='both', direction='out', length=4, left=True)
# a[0].tick_params(axis='x', which='both', direction='out', length=4, left=True)
# #a[0].minorticks_on()


# seaborn.set(font_scale=1.5, style="whitegrid")
# ax2 = a[0].twinx()
# g = seaborn.lineplot(x="DaysSinceHT", y="Index",  color = 'black',  linewidth=3, # orient='x', color = 'lightsteelblue', 
#         legend=False, data=ENSO34, ax=ax2)


# ax2.axvline(x=837, color = 'black', linestyle = '--') #test\
# ax2.set_xlim([-6300, 1100])
# ax2.set_ylim([-2, 2])
# ax2.set_yticks([-3, -2, -1, 0, 1, 2, 3])
# ax2.set_xlabel('')
# ax2.set_xlabel('Date')
# ax2.set_ylabel('Ocean Nino Index')






df_a0['Property'] = df_a0['Effective Radius (nm)']
#df_a0['Property'] = df_a0['Surface Area  (#µm^2 cm^{-3})']
df_a0['Launch'] = df_a0['Date']
df_a0 = df_a0.filter(['Location', 'Launch', 'Launch_Latitude', 'Altitude (km)', 'Theta_K', 'Press (hPa)', 'Property', 'Measurement'])
df_a2 = df_a0.filter(['Location', 'Launch', 'Launch_Latitude', 'Press (hPa)', 'Property', 'Measurement'])

#Figures for Eric Ray
df_w0_B  = df_w0[df_w0['Location'] == 'Boulder'] 
df_a3_B = df_a3[df_a3['Location'] == 'Boulder'] 

df_w0_B_lms = df_w0_B[df_w0_B['AtmosLayer'] == 'Lower Middle Stratosphere']
df_a3_B_lms = df_a3_B[df_a3_B['AtmosLayer'] == 'Lower Middle Stratosphere']
df_n2o_lms = df_n2o[df_n2o['AtmosLayer'] == 'Lower Middle Stratosphere']

df_w0_B_ms = df_w0_B[df_w0_B['AtmosLayer'] == 'Middle Stratosphere']
df_a3_B_ms = df_a3_B[df_a3_B['AtmosLayer'] == 'Middle Stratosphere']
df_n2o_ms = df_n2o[df_n2o['AtmosLayer'] == 'Middle Stratosphere']

df_w0_B_lms['H2O scaled'] = df_w0_B_lms['H2O Mg m^-2']/1000
df_w0_B_ms['H2O scaled'] = df_w0_B_ms['H2O Mg m^-2']/1000





    
x_max = 852   
xticklabs2 = ['A', 'M', 'J','J', 'A', 'S','O','N','D', "2022", 'F', 'M', 'A', 'M','J','J', 'A', 'S', 'O', 'N', 'D', "2023", 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D', "2024", 'F', 'M', 'A', 'M']
xticks2 = [ -274, -244, -213, -183, -152, -121, -91, -60, -30, 1, 31, 60, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365, 396, 424, 455,485, 516, 546, 577, 608, 638, 669, 700, 731, 760, 791, 821, 852]

#Manuscript Figure 8
seaborn.set(font_scale=1.5, style="whitegrid")
fig, ax = plt.subplots(2, 1, figsize=(8, 10), sharex=True)
g1 = seaborn.lineplot(data = df_n2o_Com_650, x="DSHT", y="N2O (ppbv)", marker = '^', markersize = 9,
                      color = 'gray', legend=False, ax=ax[0])

g2 = seaborn.lineplot(data = df_n2o_Com_500, x="DSHT", y="N2O (ppbv)", marker = '^',  markersize = 9,
                      color = 'teal', legend=False, ax=ax[0])


ax[0].set_ylabel("N2O (ppbv)")
ax[0].set_xlabel("") # Clear the x-label for the top plot
ax[0].set_xlim([-300, x_max])
ax[0].axvline(x=348, color = 'black', linestyle = '--') #test
ax[0].axvline(x=705, color = 'black', linestyle = '--') #test
ax[0].set_xlabel("")
ax[0].set_xticks(xticks2)
ax[0].set_xticklabels(xticklabs2,  ha="right",  rotation =  45)


year_indices = [i for i, label in enumerate(xticklabs2) if "202" in label]
year_xticks = [xticks2[i] for i in year_indices]
# Draw thick vertical lines for the years
for year_loc in year_xticks:
    ax[0].axvline(x=year_loc, color='lightgray', linestyle='-', linewidth=2.0, zorder=0)
    

g3 = seaborn.lineplot(data = df_a3_B_lms, 
                    x="DaysSinceHT", y="H2SO4 Mg m^-2", marker = 's', #orient='y', 
                      color = 'firebrick', legend=False, ax=ax[1])

ax[1].set_xlim([-300, x_max])
#a[0].set_xticks([-200, 0, 200, 400, 600, 800, 1000])
ax[1].set_ylim([0.75, 3.0])
ax[1].set_ylabel(r"Aerosol (${\mu}$g kg$^{-1}$)")
ax[1].axvline(x=348, color = 'black', linestyle = '--') #test
ax[1].axvline(x=705, color = 'black', linestyle = '--') #test
ax[1].set_xlabel("")
#a[0].set_xticklabels(['2021-06-15', '2022-01-01', '2022-07-20', '2023-02-05', '2023-08-24','2024-03-11','2024-09-11'], rotation = 45, ha="right")
ax[1].set_xticks(xticks2)
ax[1].set_xticklabels(xticklabs2,  ha="right",  rotation = 45)
ax[1].get_xticklabels()[b2Ind1].set_color('blue') 
ax[1].get_xticklabels()[b2Ind2].set_color('blue')
ax[1].get_xticklabels()[b2Ind3].set_color('blue')

# Draw thick vertical lines for the years
for year_loc in year_xticks:
    ax[1].axvline(x=year_loc, color='lightgray', linestyle='-', linewidth=2.0, zorder=0)

ax2 = ax[1].twinx()
g4 = seaborn.lineplot(data = df_w0_B_lms, x="DaysSinceHT", y="H2O_ppmv", marker = 'o', #orient='y', 
                      color = 'navy',ax=ax2, legend=False)
g5 = seaborn.lineplot(data = df_w0_B_ms, x="DaysSinceHT", y="H2O_ppmv", marker = 'o', #orient='y', 
                      color = 'cornflowerblue', ax=ax2, legend=False)

ax2.set_xlim([-300, x_max])
ax2.set_ylim([2.5, 7.0])
#ax2.set_xticks([-200, 0, 200, 400, 600, 800, 1000])
ax2.set_title("")
#ax2.set_xticklabels(['2021-06-15', '2022-01-01', '2022-07-20', '2023-02-05', '2023-08-24','2024-03-11','2024-09-11'], rotation = 45, ha="right")
ax2.set_xticks(xticks2)
ax2.set_xticklabels(xticklabs2,  ha="right",  rotation = 0)
ax2.get_xticklabels()[b2Ind1].set_color('blue') 
ax2.get_xticklabels()[b2Ind2].set_color('blue')
ax2.get_xticklabels()[b2Ind3].set_color('blue')
ax2.set_ylabel("Water Vapor (ppmv)")
ax2.set_xlabel("")

plt.tight_layout()
plt.show()


#N2O profiles and aerosol profiles figure\

df_n2o['Altitude1'] = pd.cut(df_n2o['Altitude (km)'], bins=AvertBins, labels = AltLabels, include_lowest=True) #
df_n2o['Altitude_f (km)'] = pd.to_numeric(df_n2o['Altitude1'], errors='coerce').fillna(0)
df_n2o_med = df_n2o.groupby(['Altitude_f (km)'], as_index = False).mean(numeric_only=True) 
df_n2o_std = df_n2o.groupby(['Altitude_f (km)'], as_index = False).std(numeric_only=True) 
df_n2o_med[' N2O sigma'] = df_n2o_std[' N2O(ppb)'] 
df_n2o_med[' N2O low'] = df_n2o_med[' N2O(ppb)'] - df_n2o_med[' N2O sigma'] 
df_n2o_med[' N2O high'] = df_n2o_med[' N2O(ppb)'] + df_n2o_med[' N2O sigma'] 

df_n2o_2023_a = df_n2o_2023[df_n2o_2023['Date'] == '2023-11-17']
df_n2o_2023_b = df_n2o_2023[df_n2o_2023['Date'] == '2023-12-21']
df_B = df_a0[df_a0['Location'] == 'Boulder']
df_B_a = df_B[df_B['Launch'] == '2023-11-17']
df_B_b = df_B[df_B['Launch'] == '2023-12-21']
df_B_w = df_w0[df_w0['Location'] == 'Boulder']
df_B_wa = df_B_w[df_B_w['Launch'] == '2023/11/17']
df_B_wb = df_B_w[df_B_w['Launch'] == '2023/12/21']
df_n2o_2023_b  = df_n2o_2023_b.iloc[0:417]

df_B_a['Property rm'] = df_B_a['Property'].rolling(window=5, min_periods=1).mean()
df_B_b['Property rm'] = df_B_b['Property'].rolling(window=5, min_periods=1).mean()

df_B_wa['Property rm'] = df_B_wa['Property'].rolling(window=5, min_periods=1).mean()
df_B_wb['Property rm'] = df_B_wb['Property'].rolling(window=5, min_periods=1).mean()

df_B_a = df_B_a[df_B_a['Property'].notna()]
df_B_b = df_B_b[df_B_b['Property'].notna()]

df_B_wa = df_B_wa[df_B_wa['Property'].notna()]
df_B_wb = df_B_wb[df_B_wb['Property'].notna()]
                


df_B[['Month', 'Year']] = df_B.apply(lambda x: pd.Series(getMonth(x['Launch']), dtype = 'float64'),axis=1)
df_B_med = df_B.groupby([ 'Altitude (km)'], as_index = False).mean(numeric_only=True) 
df_B_std = df_B.groupby([ 'Altitude (km)'], as_index = False).std(numeric_only=True) 
df_B_med['aer 1sigma'] = df_B_std['Property']
#df_B_med = df_B_med[df_B_med ['Month'] == 11]


#do a lagged correlation of the timeseries. 

#filter dataframes and remove NaN (from both dataframes?)
df_a3_B_lms_pr = df_a3_B_lms.groupby(['DaysSinceHT'],as_index=False).mean(numeric_only=True) 
df_a3_B_lms_pr = df_a3_B_lms_pr.filter(['DaysSinceHT', 'H2SO4 Mg m^-2'])
df_a3_B_lms_pr =  df_a3_B_lms_pr[df_a3_B_lms_pr['H2SO4 Mg m^-2'] > 0.5]
df_n2o_Com_500_pr = df_n2o_Com_500.filter(['DSHT', 'N2O (ppbv)'])
df_a3_B_lms_pr.dropna(inplace=True)
df_n2o_Com_500_pr.dropna(inplace=True)

#convert pandas columns to numpy arrays
x1 = df_a3_B_lms_pr['DaysSinceHT'].values
y1 = df_a3_B_lms_pr['H2SO4 Mg m^-2'].values*100
x = df_n2o_Com_500_pr['DSHT'].values
y = df_n2o_Com_500_pr['N2O (ppbv)'].values



#interpolate to single X with Numpy function use days since HTHH
ynew = np.interp(x1, x, y) #x is N2O since HTHH and y is N2O, xnew is B2SAP days since HTHH

df = pd.concat([df_a0, df_w0], axis=0)

#Figure 3??
df_n2 = pd.DataFrame()
df_n2o1 = pd.read_csv('/Users/asher/Documents/AGUAnalysisFiles/N2O_table.csv', delimiter = ',', dtype=None, low_memory=False)
df_n2['Property'] = df_n2o1['n2o']/10
df_n2['Launch'] = df_n2o1['Launch']
df_n2['Location'] = df_n2o1['location']
df_n2['Launch_Latitude'] = df_n2o1['latitude']
df_n2['Press (hPa)'] = df_n2o1['press']
df_n2['Measurement'] = 'N2O (ppbv) /10'
df_n2["Location"] = df_n2["Location"].str.replace("Scott Base", "Antarctica", case = False) 
df_n2["Location"] = df_n2["Location"].str.replace("Barrow", "Utqiagvik", case = False) 
df_n2 = df_n2.filter(['Location', 'Launch', 'Launch_Latitude', 'Press (hPa)', 'Property', 'Measurement'])

df_a2['Property'] = df_a2['Property']/100
df2 = pd.concat([df_a2, df_w2, df_n2], axis=0, ignore_index=True)

             
#COLORS FOR EACH LAUNCH
usepalette1 = 1
if usepalette1 == 1:
    palette1 = {"2019/03/20": "darkgray",
                "2019/04/08": "darkgray",
                "2019/04/08": "darkgray", 
                "2019/06/28": "darkgray",
                "2019/08/07": "darkgray",
                "2019/08/27": "darkgray",
                "2019/11/08": "darkgray", 
                "2019/12/03": "darkgray",
                "2019/12/31": "darkgray",     
                "2020/01/24": "darkgray",
                "2020/03/12": "darkgray",
                "2020/06/03": "darkgray",
                "2020/06/25": "darkgray",
                "2020/07/09": "darkgray",
                "2020/07/22": "darkgray",
                "2020/08/04": "darkgray",
                "2020/08/20": "darkgray",
                "2020/09/02": "darkgray",
                "2020/09/17": "darkgray",
                "2020/09/30": "darkgray",
                "2020/10/30": "darkgray",
                "2020/11/06": "darkgray",
                "2020/12/01": "darkgray",  
                "2021/01/04": "darkgray",
                "2021/01/22": "darkgray",
                "2021/02/01": "darkgray",
                "2021/03/01": "darkgray", 
                "2021/03/18": "darkgray", 
                "2021/04/02": "darkgray",
                "2021/04/18": "darkgray",
                "2021/04/30": "darkgray",
                "2021/05/14": "darkgray",
                "2021/06/03": "darkgray",
                "2021/06/15": "darkgray",
                "2021/06/24": "darkgray",
                "2021/07/09": "darkgray",
                "2021/07/19": "darkgray",
                "2021/08/17": "darkgray",
                "2021/09/01": "darkgray",
                "2021/09/13": "darkgray",
                '2021/10/05': "darkgray",
                '2021/10/22': "darkgray",
                '2021/11/04': "darkgray",
                '2021/12/20': "darkgray",
                '2022/02/03': "green",
                '2022/02/24': "darkgray",
                '2022/03/11': "darkgray",
                '2022/04/14': "darkgray",
                '2022/05/26': "darkgray",
                '2022/06/24': "darkgray",
                '2022/08/17': "darkgray",
                '2022/09/14': "darkgray",
                '2022/09/28': "darkgray",
                '2022/09/21': "darkgray",
                '2022/10/21': "darkgray", 
                '2022/11/04': "darkgray",
                '2022/11/21': "blue",
                '2022/12/15': "darkgray",
                '2023/01/10': "darkgray",
                '2023/02/01': "blue", #BOULDER
                '2023/03/03': "darkgray",
                '2023/03/28': "darkgray",
                '2023/04/11': "darkgray",
                '2023/05/08': "darkgray",
                '2023/05/31': "darkgray",
                '2023/06/21': "darkgray",
                '2023/07/13': "darkgray",
                '2023/08/01': "darkgray",
                '2023/08/23': "darkgray",
                '2023/09/12': "darkgray",
                '2023/09/28': "darkgray",
                '2023/10/20': "darkgray",
                '2023/11/17': "darkgray",
                '2023/12/07': "blue",
                '2023/12/21': "blue",
                '2024/01/05': "blue",
                '2024/01/23': "darkgray",
                '2024/01/29': "darkgray",
                '2024/02/21': "darkgray",
                '2022/05/04': "darkgray", #HILO
                '2022/06/01': "blue",
                '2022/11/09': "darkgray",
                '2023/02/08': "darkgray",
                '2023/08/02': "blue",
                '2023/09/20': "blue",
                '2024/01/24': "blue",
                '2019/04/25': "darkgray",
                '2019/04/30': "darkgray",
                '2019/09/03': "darkgray",
                '2020/01/27': "darkgray",
                '2020/06/19': "darkgray",
                '2020/07/23': "darkgray",
                '2020/11/17': "darkgray",
                '2021/08/31': "darkgray",
                '2021/11/03': "darkgray",
                '2022/01/24': "green",
                '2022/05/25': "blue", #LAUDER?
                '2022/08/22': "darkgray",
                '2022/10/11': "darkgray",
                '2022/12/30': "darkgray",
                '2023/01/21': "darkgray",
                '2023/03/02': "darkgray",
                '2023/06/30': "blue",
                '2023/09/04': "blue",
                '2023/11/25': "blue",
                '2024/02/22': "darkgray",
                '2022/01/21': "green", #RE?UNION
                '2022/01/22': "blue",
                '2022/01/23': "cadetblue",
                '2022/02/11': "cadetblue",
                '2022/03/12': "darkgray",
                '2022/03/31': "darkgray",
                '2022/06/09': "darkgray",
                '2022/09/30': "darkgray",
                '2022/12/08': "darkgray",
                '2023/06/16': "blue",
                '2024/09/16': "blue",
                '2023/04/18': "darkgray",
                '2022/11/14': "darkgray",
                '2022/11/18': "darkgray",
                '2023/10/07': "blue",
                '2024/08/28': "blue",
                '2024/10/05': "blue",
                '2023/10/15': "darkgray",
                '2023/03/14': "darkgray",
                '2023/03/15': "darkgray", #Alaska
                '2023/03/17': "blue",
                '2024/04/25': "blue",
                '2024/08/21': "blue",
                '2023/03/19': "darkgray",
                '2021/12/08': "darkgray",
                '2022/01/13': "darkgray",
                '2022/02/16': "green",
                '2022/03/24': "blue", #costa rica
                '2022/04/19': "darkgray",
                '2022/05/17': "darkgray",
                '2022/06/17': "darkgray",
                '2022/07/19': "darkgray",
                '2022/08/17': "darkgray",
                '2022/09/15': "darkgray",
                '2022/10/18': "darkgray",
                '2023/01/11': "darkgray",
                '2023/02/15': "black",
                '2023/03/10': "darkgray",
                '2023/04/20': "darkgray",
                '2023/04/21': "darkgray",
                '2023/05/12': "darkgray",
                '2023/06/08': "blue",
                '2023/07/07': "darkgray",
                '2023/08/16': "blue",
                '2023/09/08': "blue",
                '2023/10/17': "blue",
                '2023/11/10': "darkgray",
                '2023/12/21': "blue",
                '2024/01/10': "darkgray",
                '2024/02/14': "darkgray",
                '2024/03/20': "darkgray",
                '2021/11/01': "darkgray",
                '2021/11/28': "darkgray",
                '2022/01/27': "darkgray",
                '2022/02/26': "green",
                '2022/04/09': "blue",
                '2022/05/14': "darkgray",
                '2022/05/19': "darkgray",
                '2022/07/01': "darkgray",
                '2022/07/06': "darkgray",
                '2022/08/22': "darkgray",
                '2022/08/23': "darkgray",
                '2022/08/30': "darkgray",
                '2022/10/07': "black",
                '2022-01-22': "firebrick",
                '2022-02-11': "lightgray", 
                '2022/03/01': "lightgray",
                '2022/03/02': "blue",
                '2021/12/15': "lightgray",
                '2022/01/26': "magenta",
                '2023/09/06': "lightgray",
                '2023/10/18': "blue",
                '2022/12/20': "lightgray",
                '2022/01/11': "lightgray",
                '2023/06/28': "blue",
                '2024/03/28': "lightgray",
                '2022/04/27': "blue", #hilo
                '2022/04/06': "lightgray",
                '2023/04/26': "lightgray",
                '2023/03/08': "lightgray",
                '2023/04/19': "lightgray",
                '2024/03/12': "lightgray",
                '2023/10/14': "lightgray",
                '2023/05/24': "lightgray",
                '2023/04/27': "lightgray",
                '2023/12/04': "lightgray",
                '2022/10/12': "lightgray",
                "2019-03-20": "lightgray",
                "2019-04-08": "lightgray",
                "2019-04-08": "lightgray", 
                "2019-06-28": "lightgray",
                "2019-08-07": "lightgray",
                "2019-08-27": "lightgray",
                "2019-11-08": "lightgray", 
                "2019-12-03": "lightgray",
                "2019-12-31": "lightgray",     
                "2020-01-24": "lightgray",
                "2020-03-12": "lightgray",
                "2020-06-03": "lightgray",
                "2020-06-25": "lightgray",
                "2020-07-09": "lightgray",
                "2020-07-22": "lightgray",
                "2020-08-04": "lightgray",
                "2020-08-20": "lightgray",
                "2020-09-02": "lightgray",
                "2020-09-17": "lightgray",
                "2020-09-30": "lightgray",
                "2020-10-30": "lightgray",
                "2020-11-06": "lightgray",
                "2020-12-01": "lightgray",  
                "2021-01-04": "lightgray",
                "2021-01-22": "lightgray",
                "2021-02-01": "lightgray",
                "2021-03-01": "lightgray", 
                "2021-03-18": "lightgray", 
                "2021-04-02": "lightgray",
                "2021-04-18": "lightgray",
                "2021-04-30": "lightgray",
                "2021-05-14": "lightgray",
                "2021-06-03": "lightgray",
                "2021-06-15": "lightgray",
                "2021-06-24": "lightgray",
                "2021-07-09": "lightgray",
                "2021-07-19": "lightgray",
                "2021-08-17": "lightgray",
                "2021-09-01": "lightgray",
                "2021-09-13": "lightgray",
                '2021-10-05': "lightgray",
                '2021-10-22': "lightgray",
                '2021-11-04': "green",
                '2021-12-20': "lightgray",
                '2022-02-03': "lightgray",
                '2022-02-24': "lightgray",
                '2022-03-11': "lightgray",
                '2022-04-14': "lightgray",
                '2022-05-26': "lightgray",
                '2022-06-24': "lightgray",
                '2022-08-17': "lightgray",
                '2022-09-14': "lightgray",
                '2022-09-28': "lightgray",
                '2022-10-21': "lightgray", 
                '2022-11-04': "lightgray",
                '2022-11-21': "firebrick",
                '2022-12-15': "lightgray",
                '2023-01-10': "lightgray",
                '2023-02-01': "firebrick",
                '2023-03-03': "lightgray",
                '2023-03-28': "lightgray",
                '2023-04-11': "black",
                '2023-05-08': "black",
                '2023-05-31': "lightgray",
                '2023-06-21': "lightgray",
                '2023-07-13': "lightgray",
                '2023-08-01': "lightgray",
                '2023-08-23': "lightgray",
                '2023-09-12': "lightgray",
                '2023-09-28': "lightgray",
                '2023-10-20': "lightgray",
                '2023-11-17': "lightgray",
                '2023-12-07': "lightgray",
                '2023-12-21': "lightgray",
                '2024-01-05': "lightgray",
                '2024-01-23': "lightgray",
                '2024-01-29': "lightgray",
                '2024-02-21': "red",
                '2022-05-04': "firebrick",
                '2022-06-01': "firebrick",
                '2022-11-09': "lightgray",
                '2023-02-08': "lightgray",
                '2023-08-02': "black",
                '2023-09-20': "lightgray",
                '2024-01-24': "lightgray",
                '2019-04-25': "lightgray",
                '2019-04-30': "lightgray",
                '2019-09-03': "lightgray",
                '2020-01-27': "lightgray",
                '2020-06-19': "lightgray",
                '2020-07-23': "lightgray",
                '2020-11-17': "lightgray",
                '2021-08-31': "green",
                '2021-11-03': "lightgray",
                '2022-01-24': "lightgray",
                '2022-05-25': "firebrick",
                '2022-08-22': "lightgray",
                '2022-10-11': "lightgray",
                '2022-12-30': "lightgray",
                '2023-01-21': "lightgray",
                '2023-03-02': "lightgray",
                '2023-06-30': "lightgray",
                '2023-09-04': "lightgray",
                '2023-11-25': "red",
                '2024-02-22': "red",
                '2022-01-21': "lightgray",
                '2022-01-22': "firebrick",
                '2022-01-23': "lightgray",
                '2022-02-11': "lightgray",
                '2022-03-12': "lightgray",
                '2022-03-31': "lightgray",
                '2022-06-09': "lightgray",
                '2022-09-30': "lightgray",
                '2022-12-08': "black",
                '2023-06-16': "red",
                '2023-04-18': "lightgray",
                '2022-11-14': "lightgray",
                '2022-11-18': "lightgray",
                '2023-10-07': "firebrick",
                '2024-08-28': "firebrick",
                '2024-10-05': "firebrick",
                '2023-10-15': "lightgray",
                '2023-03-14': "lightgray",
                '2023-03-15': "lightgray",
                '2023-03-17': "firebrick",
                '2024-04-25': "firebrick",
                '2024-08-21': "firebrick",
                '2023-03-19': "lightgray",
                "Unassigned": "lightgray"}

    hueorder_w = ['2022/02/03', '2022/02/24','2022/03/11', '2022/04/14', '2022/05/26','2022/06/24', '2022/08/17', '2022/09/14', '2022/09/28','2022/09/21', '2022/10/21', '2022/11/04',
                    '2022/12/15', #Boulder CO?
                    '2023/03/03','2023/03/28','2023/05/08','2023/05/31','2023/06/21','2023/07/13','2023/08/01','2023/08/23','2023/09/12','2023/09/28','2023/10/20',
                    '2023/11/17','2023/12/07','2023/12/21','2024/01/05','2024/01/23','2024/01/29','2024/02/21', #Boulder CO
                    '2022/06/01','2022/11/09','2023/02/08','2023/08/02','2023/10/17','2024/01/24', #Hilo HAWAII 
                    '2022/01/24', '2022/08/22','2022/10/11','2022/12/30','2023/01/21','2023/03/02','2023/06/30','2023/09/04','2023/11/25','2024/02/22','2022/01/21', #Lauder NZ
                    '2022/02/11','2022/03/12','2022/03/31','2022/06/09','2022/09/30','2022/12/08','2023/06/16','2023/04/18', #Reunion
                    '2022/11/18','2023/10/07', '2023/10/15', #Scott Base AT 
                    '2023/03/14','2023/03/15', '2023/03/19',  #Barrow AK
                    '2021/12/08','2022/01/13','2022/02/16', #San Jose CR
                    '2022/04/19','2022/05/17', '2022/06/17','2022/07/19', '2022/08/17', '2022/09/15','2022/10/18', '2023/01/11', '2023/02/15', '2023/03/10', '2023/04/20', '2023/04/21', '2023/05/12', #San Jose CR
                    '2023/06/08','2023/07/07','2023/08/16','2023/09/08','2023/10/17','2023/11/10', '2023/12/21','2024/01/10','2024/02/14','2024/03/20','2021/11/01','2021/11/28','2022/01/27','2022/02/26',
                    '2022/05/14','2022/05/19','2022/07/01','2022/07/06','2022/08/22','2022/08/23','2022/08/30','2022/10/07', #Lijian Chin
                    '2022/11/21','2023/01/10', '2023/02/01','2022/05/04','2022/05/25','2022/01/22', '2022/11/14', '2023/03/17', '2022/03/24','2022/04/09', '2023/04/11', '2022/01/23' #ALL BLUE
                    ] 
    hueorder_aB = ['2022-02-11', '2022-02-03','2022-02-24','2022-03-11','2022-04-14',
                '2022-05-26', '2022-06-24','2022-08-17','2022-09-14','2022-09-28','2022-10-21', '2022-11-04',
                '2022-12-15', '2023-03-03','2023-03-28','2023-05-08','2023-05-31','2023-06-21','2023-07-13','2023-08-01','2023-08-23','2023-09-12', #Boulder
                '2023-09-28','2023-10-20','2023-11-17','2023-12-07','2023-12-21','2024-01-05','2024-01-23','2024-01-29','2024-02-21',  '2022-01-21', '2023-02-01', '2023-01-10', '2023-04-11', '2022-11-21']
    hueorder_aH = ['2022-11-09','2023-02-08','2022-05-04', '2022-06-01'] #hilo  '2023-08-02','2023-09-20','2024-01-24',
    hueorder_aNZ = [ '2022-01-24', '2023-06-30','2023-09-04','2023-11-25','2024-02-22','2022-10-11','2022-12-30','2023-01-21', '2022-05-25'] #lauder        #,     ,      '2022-08-22', '2023-03-02',
    hueorder_aRI = ['2022-01-23','2022-02-11','2022-03-12','2022-03-31','2022-06-09', '2022-09-30', '2022-12-08', '2022-01-22'] #Reunion  ,'2023-06-16',
    hueorder_aAT = ['2022-11-18','2023-10-15', '2023-10-07', '2022-11-14'] #Scott Base
    hueorder_aAK = ['2023-03-14', '2023-03-19', '2023-03-17','2023-03-15'] #Barrow
                
    hueorder_oNZ = ['2022-01-24', '2023-06-30','2023-09-04','2022-10-11','2022-12-30','2023-01-21', '2022-05-25'] #lauder        #,     ,      '2022-08-22',
    
    
    hueorder_w2 = ['2022/02/03', '2022/11/04',
                    '2023/03/03','2024/02/21', #Boulder CO
                    '2022/06/01','2023/08/02', #Hilo HAWAII 
                    '2022/01/24', '2023/09/04', #Lauder NZ
                    '2022/02/11','2022/09/30', #Reunion
                    '2023/10/07',  #Scott Base AT 
                    '2023/03/15',  #Barrow AK
                    '2022/02/16', #San Jose CR
                    '2023/03/10', #San Jose CR
                    '2023/06/08','2022/02/26', #Lijian Chin
                    '2022/11/21', '2023/02/01','2022/05/04','2022/05/25','2022/01/22',  '2023/03/17', '2022/03/24','2022/04/09', '2023/04/11' #ALL BLUE
                    ] 
    hueorder_aB2 = ['2022-03-11', '2022-11-04',
                '2023-05-31']
    hueorder_aH2 = ['2023-02-08','2022-05-04', '2022-06-01'] #hilo  '2023-08-02','2023-09-20','2024-01-24',
    hueorder_aNZ2 = [ '2022-01-24', '2023-06-30','2022-05-25'] #lauder        #,     ,      '2022-08-22', '2023-03-02',
    hueorder_aRI2 = ['2022-01-23','2022-02-11','2022-03-12','2022-03-31','2022-06-09', '2022-09-30', '2022-12-08', '2022-01-22'] #Reunion  ,'2023-06-16',
    hueorder_aAT2 = ['2023-10-07', '2022-11-14'] #Scott Base
    hueorder_aAK2 = [ '2023-03-19', '2023-03-17',] #Barrow
                
    hueorder_oNZ = [ '2022-01-24', '2023-06-30','2023-09-04','2022-10-11','2022-12-30','2023-01-21', '2022-05-25'] #lauder        #,     ,      '2022-08-22',
    
    hueorder_w3 =  [ '2023/02/01','2023/10/07' , '2022/04/27','2022/05/25','2022/01/22', '2022/03/24', '2024/04/25']#ALL BLUE #begining of AEROSOL PLUME for another plot '2022/11/21' other?? '2023/11/25' is LAUDER... '2023/11/25'
    hueorder_aB3 = [ '2023-02-01'] #'2022-11-21', boulder
    hueorder_aH3 = [] #hilo  '2022-06-01' '2023-08-02','2023-09-20','2024-01-24',
    hueorder_aNZ3 = ['2022-05-25'] #lauder        #,     ,      '2022-08-22', '2023-03-02',
    hueorder_aRI3 = ['2022-01-22'] #Reunion  ,'2023-06-16',
    hueorder_aAT3 = ['2023-10-07'] #Scott Base
    hueorder_aAK3 = [] #Barrow
                
    
    hueorder_w4 =  ['2023/11/25',  '2023/08/16', '2023/10/18', '2024/01/05']#ALL BLUE  '2024/01/05', #['2023/06/28'] #LAUDER OLD PROFILE '2023/09/20'
    hueorder_w5 =  ['2023/06/08', '2023/06/28']#CR and Hilo Hawaii
    hueorder_w6 =  ['2023/09/08', '2023/08/02']#CR and Hilo Hawaii
    hueorder_w7 =  ['2023/10/17', '2023/10/18']#CR and Hilo Hawaii
    
    hueorder_w8 =  ['2023/06/08','2023/09/08', '2023/10/17']#CR 
    hueorder_w9 =  ['2023/08/02', '2023/10/18' ]#Hilo Hawaii

    
    
    hueorder_aB4 = ['2023-12-07']
    hueorder_aH4 = ['2023-08-02'] #hilo  '2023-08-02','2023-09-20','2024-01-24',
    hueorder_aNZ4 = ['2024-02-22'] #lauder        #,     ,     '2023-11-25', '2022-08-22', '2023-03-02',
    hueorder_aRI4 = ['2023-03-02'] #Reunion  ,'2023-06-16',
    hueorder_aAT4 = ['2024-08-28'] #SPO
    hueorder_aAK4 = ['2024-08-21'] #Barrow


#plot with ALTITUDE
df_a1 = df_a0[df_a0['Altitude (km)'] != 0]
df_w1 = df_w0[df_w0['Altitude (km)'] != 0]
df_w0["Location"] = df_w0["Location"].str.replace("Barrow", "Utqiagvik", case = False) 

#fig, ax = plt.subplots() 
seaborn.set(font_scale=1.5, style="ticks")
df = df.sort_values(by=['Location', 'Measurement', 'Altitude (km)'])
df.reset_index(inplace = True, drop=True)


#pull in April 2025 Barrow profile and plot in figure 1
path = '/Users/asher/Documents/B2SAP_ict/'
os.chdir(path)
      
filelist = glob.glob('*.ict')
for file in filelist:
            
    print(file)
    
    #read in fle2 H2O dataset 
    #ADD/CREATE A THETA PRODUCT...
    # #load csvs of balloon data created from this script FLE2
    df_a_Barrow_ad=pd.read_csv(file, delimiter = ',', header = 81, dtype=None, low_memory=False)


    
#Manuscript Figure 1 
#Figure 1a
g = seaborn.relplot(x="Property", y="Altitude (km)", kind='line', orient='y', #marker = '.', 
        hue = 'Launch', hue_order= hueorder_w3, palette = palette1, col = 'Location',  col_order = (['Reunion' ]), 
        legend=False, data=df_w0, linewidth = 2, facet_kws={'sharey': True, 'sharex': False})

g.set(xscale='linear', yscale='linear')
g.set(ylim=[8, 30])

special_axes = 1
if special_axes == 1:
    a = g.axes.flatten()
    a[0].set_xlim([1, 400]) 
    a[0].spines['bottom'].set_color('blue')
    a[0].tick_params(axis='x', colors='blue')
    a[0].set(xlabel=" Water Vapor (ppmv) ")
    a[0].set_title("Reunion Is. 20S")
    a[0].xaxis.label.set_color('blue')
    a[0].axhline(y=16.50, color = 'black', linestyle = '--') #tropopause

df_a0["Property_r"] = df_a0["Property"].rolling(3).mean()
for location, ax in g.axes_dict.items():  # axes_dict is new in seaborn 0.11.2
    ax1 = ax.twiny()
    ax2 = ax.twinx()
    if location == 'Reunion':
        hueorder_a = hueorder_aRI3
        y_tick_labels = ['285', '355', '450', '620', '']
        x_lab = "Effective Radius (nm)"
        xlimits = [70, 420]
        
    g2 = seaborn.lineplot(data=df_a0[df_a0['Location'] == location], x="Property", y="Altitude (km)", orient='y', #marker = '.',
                      hue = 'Launch', hue_order = hueorder_a, linewidth = 2, palette = palette1, ax=ax1, legend=False)
    g2.set(ylim=[8, 30])
    g2.set(xlim=xlimits)
    ax1.spines['top'].set_color('firebrick')
    ax1.spines['bottom'].set_color('blue')
    ax1.tick_params(axis='x', colors='firebrick')
    ax2.set(ylim=[8, 30])
    ax2.set(yticks=[10, 15, 20, 25, 30])
    ax2.set(ylabel=r" ${\Theta}$ (K)")
    ax1.set(xlabel= x_lab )
    ax1.xaxis.label.set_color('firebrick')
  #  a[0].set_xticklabels(['2021-06-15', '2022-01-01', '2022-07-20', '2023-02-05', '2023-08-24','2024-03-11','2024-09-11'], rotation = 45, ha="right")
    ax2.set_yticklabels(y_tick_labels) #, rotation = 45, ha="left")

##Figure 1b
g = seaborn.relplot(x="Property", y="Altitude (km)", kind='line', orient='y', #marker = '.', 
         hue = 'Launch', hue_order= hueorder_w3, palette = palette1, col = 'Location',  col_order = (['Hilo' ]), 
         legend=False, data=df_w0, linewidth = 2, facet_kws={'sharey': True, 'sharex': False})

g.set(xscale='linear', yscale='linear')
g.set(ylim=[8, 30])

special_axes = 1
if special_axes == 1:
    a = g.axes.flatten()
    a[0].set_xlim([2, 10]) 
    a[0].spines['bottom'].set_color('blue')
    a[0].tick_params(axis='x', colors='blue')
    a[0].set(xlabel=" Water Vapor (ppmv) ")
    a[0].xaxis.label.set_color('blue')
    a[0].set_title("Hilo 20N")
    a[0].axhline(y=15.123, color = 'black', linestyle = '--')

df_a0["Property_r"] = df_a0["Property"].rolling(3).mean()
for location, ax in g.axes_dict.items():  # axes_dict is new in seaborn 0.11.2
     ax1 = ax.twiny()
     ax2 = ax.twinx()
     if location == 'Hilo':
        hueorder_a = hueorder_aH3
        x_lab = "Lidar Backscattering Ratio"
        y_tick_labels = ['340', '365', '470', '620', '']
        g2 = seaborn.lineplot(data=MLOlidar, x="Backscatter Ratio", y="Altitude (km)", orient='y', #marker = '.',
                          color= "firebrick", linewidth = 2, ax=ax1, legend=False)
        xlimits = [900, 2000]
         
     g2 = seaborn.lineplot(data=df_a0[df_a0['Location'] == location], x="Property", y="Altitude (km)", orient='y', #marker = '.',
                       hue = 'Launch', hue_order = hueorder_a, linewidth = 2, palette = palette1, ax=ax1, legend=False)
     g2.set(ylim=[8, 30])
     g2.set(xlim=xlimits)
     ax1.spines['top'].set_color('firebrick')
     ax1.spines['bottom'].set_color('blue')
     ax1.tick_params(axis='x', colors='firebrick')
     ax2.set(ylim=[8, 30])
     ax2.set(yticks=[10, 15, 20, 25, 30])
     ax2.set(ylabel=r" ${\Theta}$ (K)")
     ax1.set(xlabel= x_lab )
     ax1.xaxis.label.set_color('firebrick')
   #  a[0].set_xticklabels(['2021-06-15', '2022-01-01', '2022-07-20', '2023-02-05', '2023-08-24','2024-03-11','2024-09-11'], rotation = 45, ha="right")
     ax2.set_yticklabels(y_tick_labels) #, rotation = 45, ha="left")
   
plt.tight_layout()
plt.show()

##Figure 1c
g = seaborn.relplot(x="Property", y="Altitude (km)", kind='line', orient='y', #marker = '.', 
         hue = 'Launch', hue_order= hueorder_w3, palette = palette1, col = 'Location',  col_order = (['Lauder' ]), 
         legend=False, data=df_w0, linewidth = 2, facet_kws={'sharey': True, 'sharex': False})

g.set(xscale='linear', yscale='linear')
g.set(ylim=[8, 30])

special_axes = 1
if special_axes == 1:
    a = g.axes.flatten()
    a[0].set_xlim([1, 20]) 
    a[0].spines['bottom'].set_color('blue')
    a[0].tick_params(axis='x', colors='blue')
    a[0].set(xlabel=" Water Vapor (ppmv) ")
    a[0].xaxis.label.set_color('blue')
    a[0].set_title("Lauder 45S")
    a[0].axhline(y=11.123, color = 'black', linestyle = '--')

df_a0["Property_r"] = df_a0["Property"].rolling(3).mean()
for location, ax in g.axes_dict.items():  # axes_dict is new in seaborn 0.11.2
     ax1 = ax.twiny()
     ax2 = ax.twinx()
     if location == 'Lauder':
        hueorder_a = hueorder_aNZ3
        y_tick_labels = ['320', '400', '500', '620', '']
        x_lab = "Effective Radius (nm)"
        xlimits = [70, 420]
        
     g2 = seaborn.lineplot(data=df_a0[df_a0['Location'] == location], x="Property", y="Altitude (km)", orient='y', #marker = '.',
                       hue = 'Launch', hue_order = hueorder_a, linewidth = 2, palette = palette1, ax=ax1, legend=False)
     g2.set(ylim=[8, 30])
     g2.set(xlim=xlimits)
     ax1.spines['top'].set_color('firebrick')
     ax1.spines['bottom'].set_color('blue')
     ax1.tick_params(axis='x', colors='firebrick')
     ax2.set(ylim=[8, 30])
     ax2.set(yticks=[10, 15, 20, 25, 30])
     ax2.set(ylabel=r" ${\Theta}$ (K)")
     ax1.set(xlabel= x_lab )
     ax1.xaxis.label.set_color('firebrick')
   #  a[0].set_xticklabels(['2021-06-15', '2022-01-01', '2022-07-20', '2023-02-05', '2023-08-24','2024-03-11','2024-09-11'], rotation = 45, ha="right")
     ax2.set_yticklabels(y_tick_labels) #, rotation = 45, ha="left")
   
plt.tight_layout()
plt.show()



##Figure 1d
g = seaborn.relplot(x="Property", y="Altitude (km)", kind='line', orient='y', #marker = '.', 
         hue = 'Launch', hue_order= hueorder_w3, palette = palette1, col = 'Location',  col_order = (['Boulder' ]), 
         legend=False, data=df_w0, linewidth = 2, facet_kws={'sharey': True, 'sharex': False})

g.set(xscale='linear', yscale='linear')
g.set(ylim=[8, 30])

special_axes = 1
if special_axes == 1:
    a = g.axes.flatten()
    a[0].set_xlim([2, 10]) 
    a[0].spines['bottom'].set_color('blue')
    a[0].tick_params(axis='x', colors='blue')
    a[0].set(xlabel=" Water Vapor (ppmv) ")
    a[0].xaxis.label.set_color('blue')
    a[0].set_title("Boulder 40N")
    a[0].axhline(y=10.124, color = 'black', linestyle = '--')
    a[0].axhline(y=14.875, color = 'black', linestyle = '--')
df_a0["Property_r"] = df_a0["Property"].rolling(3).mean()
for location, ax in g.axes_dict.items():  # axes_dict is new in seaborn 0.11.2
     ax1 = ax.twiny()
     ax2 = ax.twinx()
     if location == 'Boulder':
        hueorder_a = hueorder_aB3
        y_tick_labels = ['325', '400', '500', '635', '']
        x_lab = "Effective Radius (nm)"
        xlimits = [70, 420]
        
     g2 = seaborn.lineplot(data=df_a0[df_a0['Location'] == location], x="Property", y="Altitude (km)", orient='y', #marker = '.',
                       hue = 'Launch', hue_order = hueorder_a, linewidth = 2, palette = palette1, ax=ax1, legend=False)
     g2.set(ylim=[8, 30])
     g2.set(xlim=xlimits)
     ax1.spines['top'].set_color('firebrick')
     ax1.spines['bottom'].set_color('blue')
     ax1.tick_params(axis='x', colors='firebrick')
     ax2.set(ylim=[8, 30])
     ax2.set(yticks=[10, 15, 20, 25, 30])
     ax2.set(ylabel=r" ${\Theta}$ (K)")
     ax1.set(xlabel= x_lab )
     ax1.xaxis.label.set_color('firebrick')
   #  a[0].set_xticklabels(['2021-06-15', '2022-01-01', '2022-07-20', '2023-02-05', '2023-08-24','2024-03-11','2024-09-11'], rotation = 45, ha="right")
     ax2.set_yticklabels(y_tick_labels) #, rotation = 45, ha="left")
   
plt.tight_layout()
plt.show()



df_Lau_p1 = df_w0[df_w0['Location'] == 'Lauder']
df_Lau_p1 = df_Lau_p1 [df_Lau_p1 ['Launch'] == '2022/05/25']
df_Lau_p1 = df_Lau_p1.filter(['Altitude (km)', 'Property'])
df_Lau_p1b = df_a0[df_a0['Location'] == 'Lauder']
df_Lau_p1b = df_Lau_p1b [df_Lau_p1b ['Launch'] == '2022-05-25']
df_Lau_p1b = df_Lau_p1b.filter(['Altitude (km)', 'Property'])

#add MLS mean for each location 2004-2021...
df_w_all[['Month', 'Year']] = df_w_all.apply(lambda x: pd.Series(getMonth(x['Launch']), dtype = 'float64'),axis=1)
#replace nans with zeros..
#df_ap2 = df_w_all.groupby(['Location',  'Month', 'Altitude (km)'], as_index = False).agg({'H2O_ppmv': ['mean', 'std']})
df_ap = df_w_all.groupby(['Location',  'Month', 'Altitude (km)' ],as_index=False).mean(numeric_only=True) 

                 
df_ap['Pressure'] = df_ap['Press (hPa)']
df_ap_sd = df_w_all.groupby(['Location',  'Month', 'Altitude (km)' ],as_index=False).std(numeric_only=True) 

df_ap_Bou = df_w_all[df_w_all['Location'] == 'Boulder']
df_ap_Bou_recent = df_ap_Bou[df_ap_Bou['Year'] > 2018]
df_ap_Bou_recent = df_ap_Bou_recent[df_ap_Bou_recent['Year'] < 2022]   
df_ap_Bou_2019_2022 = df_ap_Bou_recent.groupby(['Month', 'Altitude (km)' ],as_index=False).mean(numeric_only=True) 
df_ap_Bou_2019_2022_std = df_ap_Bou_recent.groupby(['Month', 'Altitude (km)' ],as_index=False).std(numeric_only=True) 
df_ap_Bou_2019_2022[' H2O sigma'] = df_ap_Bou_2019_2022_std['H2O_ppmv']
df_ap_Bou_2019_2022 = df_ap_Bou_2019_2022[df_ap_Bou_2019_2022['Month'] == 11]
df_ap_Bou_2019_2022['H2O rm'] = df_ap_Bou_2019_2022['H2O_ppmv'].rolling(window=5, min_periods=1).mean()
df_ap_Bou_2019_2022['H2O sigma rm'] = df_ap_Bou_2019_2022[' H2O sigma'].rolling(window=5, min_periods=1).mean()
df_ap_Bou_2019_2022.loc[df_ap_Bou_2019_2022['H2O sigma rm'] < 0.1, 'H2O sigma rm'] = np.nan
df_ap_Bou_2019_2022['H2O sigma rm']  = df_ap_Bou_2019_2022['H2O sigma rm'].fillna(method='ffill')
df_ap_Bou_2019_2022['H2O low'] = df_ap_Bou_2019_2022['H2O rm'] - df_ap_Bou_2019_2022['H2O sigma rm']
df_ap_Bou_2019_2022['H2O high'] = df_ap_Bou_2019_2022['H2O rm'] + df_ap_Bou_2019_2022['H2O sigma rm']

df_B_med['aer rm'] = df_B_med['Property'].rolling(window=5, min_periods=1).mean()
df_B_med['aer 1sigma'] = df_B_med['aer 1sigma'].rolling(window=5, min_periods=1).mean()
df_B_med['aer low'] = df_B_med['aer rm'] - df_B_med['aer 1sigma']
df_B_med['aer high'] = df_B_med['aer rm'] + df_B_med['aer 1sigma']


#FIGURE S3 supporting figure 3
fig, (ax1,ax3, ax2) = plt.subplots(nrows=1, ncols=3,sharex=False, sharey=True) 
ax3.plot(df_B_med['aer rm'], df_B_med['Altitude (km)'], '-', color="#87ceeb", linewidth = 3) #light blue
ax3.fill_betweenx(y=df_B_med['Altitude (km)'], x1=df_B_med['aer low'], x2 = df_B_med['aer high'], color="#87ceeb", alpha=0.3)
ax3.plot(df_B_b['Property rm'],df_B_b['Altitude (km)'], '-',  color="#d55e00", linewidth = 3) #vermillion
ax3.plot(df_B_a['Property rm'],df_B_a['Altitude (km)'], '-', color="#de8f05", linewidth = 3) #orangeish
ax3.set_xlim(80, 300)
ax3.set_ylim(10, 26)
ax3.set_xlabel('Effective Radius (nm)')
ax3.set_yticks([10,12,14,16,18,20,22,24,26])
ax3.set_xticks([100,150,200,250,300])
ax3.minorticks_on()
ax3.tick_params(axis='y', which='both', direction='out', length=4, left=True)
ax3.tick_params(axis='x', which='both', direction='out', length=4, bottom=True)

# Add 'c.' to the third subplot
ax3.text(x=0.8, y=0.9, s='c.', transform=ax3.transAxes, 
          fontsize=14, fontweight='bold', ha='left', va='top', 
          bbox=dict(boxstyle='square', facecolor='white', alpha=0.8))

ax_t3 = ax3.twinx()
ax_t3.set_ylim(10, 26)
twin_ytick_labels = ['']
ax_t3.set_yticklabels(twin_ytick_labels) 


ax2.plot(df_ap_Bou_2019_2022['H2O rm'], df_ap_Bou_2019_2022['Altitude (km)'], '-', color="#87ceeb", linewidth=3, label='Baseline (Median Profile)')
ax2.plot(df_B_wb['Property rm'],df_B_wb['Altitude (km)'], '-',  color="#d55e00", linewidth = 3, label='2023/12/21')
ax2.plot(df_B_wa['Property rm'],df_B_wa['Altitude (km)'], '-', color="#de8f05", linewidth = 3, label='2023/11/17')
ax2.fill_betweenx(y=df_ap_Bou_2019_2022['Altitude (km)'], x1=df_ap_Bou_2019_2022['H2O low'], x2 = df_ap_Bou_2019_2022['H2O high'], color="#87ceeb", alpha=0.3)

ax2.set_xlim(3, 9)
ax2.set_ylim(10, 26)
ax2.set_xlabel('Water Vapor (ppmv)')
ax2.set_yticks([10,12,14,16,18,20,22,24,26])
ax2.set_xticks([3,4,5,6,7,8,9])
ax2.minorticks_on()
ax2.tick_params(axis='y', which='both', direction='out', length=4, left=True)
ax2.tick_params(axis='x', which='both', direction='out', length=4, bottom=True)

# Add 'b.' to the second subplot
ax2.text(x=0.8, y=0.9, s='b.', transform=ax2.transAxes, 
          fontsize=14, fontweight='bold', ha='left', va='top', 
          bbox=dict(boxstyle='square', facecolor='white', alpha=0.8))

ax_t2 = ax2.twinx()
ax_t2.set_ylim(10, 26)
twin_ytick_labels = ['320', '345', '380', '410', '440', '490', '535', '590', '650']
ax_t2.set_yticklabels(twin_ytick_labels) 
ax_t2.set_ylabel(r"${\Theta}$ (K)") 

ax1.errorbar(x= df_n2o_2023_b[' N2O(ppb)'], y=df_n2o_2023_b['Altitude (km)'], xerr = df_n2o_2023_b[' n2o_err'], yerr = [df_n2o_2023_b[' alt_err_n2o-(m)']/1000, df_n2o_2023_b[' alt_err_n2o+(m)']/1000], fmt = '^', capsize = 5, color="#d55e00")
ax1.errorbar(x= df_n2o_2023_a[' N2O(ppb)'], y=df_n2o_2023_a['Altitude (km)'], xerr = df_n2o_2023_a[' n2o_err'], yerr = [df_n2o_2023_a[' alt_err_n2o-(m)']/1000, df_n2o_2023_a[' alt_err_n2o+(m)']/1000], fmt = '^', capsize = 5, color="#de8f05")
ax1.plot(df_n2o_med[' N2O(ppb)'], df_n2o_med['Altitude_f (km)'], '-', color="#87ceeb", linewidth = 3)
ax1.fill_betweenx(y=df_n2o_med['Altitude (km)'], x1=df_n2o_med[' N2O low'], x2 = df_n2o_med[' N2O high'], color="#87ceeb", alpha=0.3)
ax1.set_ylim(10, 26)
ax1.set_xlim(100, 350)
ax1.set_ylabel('Altitude (km)')
ax1.set_xlabel('N2O (ppb)')
ax1.set_yticks([10,12,14,16,18,20,22,24,26])
ax1.set_xticks([100,150,200,250,300, 350])
ax1.minorticks_on()
ax1.tick_params(axis='y', which='both', direction='out', length=4, left=True)
ax1.tick_params(axis='x', which='both', direction='out', length=4, bottom=True)

# Add 'a.' to the first subplot
ax1.text(x=0.8, y=0.9, s='a.', transform=ax1.transAxes, 
          fontsize=14, fontweight='bold', ha='left', va='top', 
          bbox=dict(boxstyle='square', facecolor='white', alpha=0.8))

ax_t = ax1.twinx()
ax_t.set_ylim(10, 26)
twin_ytick_labels = ['']
ax_t.set_yticklabels(twin_ytick_labels) 

plt.tight_layout()
plt.show()




df_ap1 = df_ap.filter(['Location',  'Month', 'Altitude (km)', 'Press (hPa)', 'H2O_ppmv', 'O3_ppmv'])
df_ap1['sd'] = df_ap_sd['H2O_ppmv']
df_ap1['H2O_u'] = df_ap1['H2O_ppmv'] + df_ap1['sd']*2
df_ap1['H2O_l'] = df_ap1['H2O_ppmv'] - df_ap1['sd']*2



#add MLS mean for each location 2004-2021...
df_w0[['Month', 'Yr']] = df_w0.apply(lambda x: pd.Series(getMonth(x['Launch'])), axis=1)
df_ap_mls = df_w0.groupby(['Location', 'Month', 'Altitude (km)' ],as_index=False).mean(numeric_only=True) 
df_ap_mls['Pressure'] = df_ap_mls['Press (hPa)']
df_ap_mls = df_ap_mls.filter(['Location', 'Month', 'Altitude (km)', 'Pressure'])
df_ap_mls = df_ap_mls.sort_values(['Pressure', 'Location', 'Month'])

#calculate H2O entry
df_MLS_Entry = df_MLS_f[df_MLS_f['Pressure'] > 82]
df_MLS_Entry = df_MLS_Entry[df_MLS_Entry['Pressure'] < 83]
df_MLS_Entry_H = df_MLS_Entry[df_MLS_Entry['Location'] == 'Hilo']
df_MLS_Entry = df_MLS_Entry[df_MLS_Entry['Location'] == 'SanJose']
df_MLS_Entry_H = df_MLS_Entry_H.groupby(['Month' ],as_index=False).mean(numeric_only=True) 
df_MLS_Entry = df_MLS_Entry.groupby(['Month' ],as_index=False).mean(numeric_only=True) 

df_CFH_Entry = df_w0[df_w0['Location'] == 'SanJose']
df_CFH_Entry = df_CFH_Entry[df_CFH_Entry['Theta_K'] <= 420]
df_CFH_Entry = df_CFH_Entry[df_CFH_Entry['Theta_K'] > 390]
df_CFH_Entry = df_CFH_Entry.groupby(['Yr','Month'],as_index=False).mean(numeric_only=True) 
#df_CFH_Entry = df_CFH_Entry.groupby(['Launch'],as_index=False).mean(numeric_only=True) 
df_CFH_Entry['Theta'] = '390 K'

df_FPH_Entry = df_w0[df_w0['Location'] == 'Hilo']
df_FPH_Entry = df_FPH_Entry[df_FPH_Entry['Theta_K'] <= 420]
df_FPH_Entry = df_FPH_Entry[df_FPH_Entry['Theta_K'] > 390]
df_FPH_Entry = df_FPH_Entry.groupby(['Yr','Month'],as_index=False).mean(numeric_only=True) 
#df_CFH_Entry = df_CFH_Entry.groupby(['Launch'],as_index=False).mean(numeric_only=True) 
df_FPH_Entry['Theta'] = '390 K'


df_CFH_LS = df_w0[df_w0['Location'] == 'SanJose']
df_CFH_LS = df_CFH_LS[df_CFH_LS['Theta_K'] <= 420]
df_CFH_LS = df_CFH_LS[df_CFH_LS['Theta_K'] > 390]
df_CFH_LS = df_CFH_LS.groupby(['Yr','Month'],as_index=False).mean(numeric_only=True) 
#df_CFH_LS = df_CFH_LS.groupby(['Launch'],as_index=False).mean(numeric_only=True) 
df_CFH_LS['Theta'] = '410 K'

df_CFH_LS_Entry = pd.concat([df_CFH_LS, df_CFH_Entry],ignore_index=True, axis=0)

df_H2O_Entry = pd.merge(df_MLS_Entry, df_CFH_Entry, how='left', on=['Month'])
df_H2O_Entry_H = pd.merge(df_MLS_Entry_H, df_FPH_Entry, how='left', on=['Month'])

df_H2O_Entry['H2O_Anomaly'] = df_H2O_Entry['H2O_ppmv'] - df_H2O_Entry['H2O (ppmv)'] - 0.25 #CFH - 2005-2021 MLS Climatology at that level (adjusted median anomaly over the whole timeseries which is not zero)
df_H2O_Entry_H['H2O_Anomaly'] = df_H2O_Entry_H['H2O_ppmv'] - df_H2O_Entry_H['H2O (ppmv)']

df_H2O_Entry_f = df_H2O_Entry.groupby(['Yr','Month'],as_index=False).mean(numeric_only=True) 
df_H2O_Entry_H_f = df_H2O_Entry_H.groupby(['Yr','Month'],as_index=False).mean(numeric_only=True) 




df_CFH_LS_Entry['Change_Month'] = df_CFH_LS_Entry['Month'].diff()
df_CFH_LS_Entry['Change_Month_f']  = np.where(df_CFH_LS_Entry.Change_Month < 0, df_CFH_LS_Entry.Change_Month + 12, df_CFH_LS_Entry.Change_Month)
df_CFH_LS_Entry['Monthly Change'] = df_CFH_LS_Entry['H2O_ppmv'].diff()/df_CFH_LS_Entry['Change_Month_f']
#df_H2O_Entry_f['Additional Change'] = df_H2O_Entry_f['Change_CFH'] - df_H2O_Entry_f['Change MLS Clim.']

df_CFH_LS_Entry_f = df_CFH_LS_Entry.filter([ 'Yr', 'Month', 'DaysSinceHT', 'Theta', 'Monthly Change'])
df_CFH_LS_Entry_f  = df_CFH_LS_Entry_f [df_CFH_LS_Entry_f ['DaysSinceHT'] >= -2500]
df_CFH_LS_Entry_f  = df_CFH_LS_Entry_f [df_CFH_LS_Entry_f ['DaysSinceHT'] <= 1000]





xticks1a = [ -274, -244, -213, -183, -152, -121, -91, -60, -30, 1, 31, 60, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365, 396, 424, 455,485, 516, 546, 577, 608, 638, 669, 700, 731, 760, 791, 821, 852, 882, 913, 944, 974, 1005, 1035, 1066, 1097]
xticklabs1a = [ 'A', 'M', 'J','J', 'A', 'S','O','N','D', '2022', 'F', 'M', 'A', 'M','J','J', 'A', 'S', 'O', 'N', 'D', '2023', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D', '2024', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D', '2025']


df_traj = pd.read_csv('/Users/asher/Documents/CurrentDocs/Traj_H2O_anomaly.csv', sep=',', dtype=None, engine='python')
df_mls_20S_20N = pd.read_csv('/Users/asher/Documents/CurrentDocs/MLS_20S20N_ZM_TS.csv', sep=',', dtype=None, engine='python')
df_mls_20S_20N['Measurement'] = 'MLS'
df_mls_20S_20N['DateString'] =  df_mls_20S_20N.apply(lambda x: YrM2DS(x['Year'], x['Month']), axis=1)
df_mls_20S_20N['DaysSinceHT'] = df_mls_20S_20N.apply(lambda x: conDS2D(x['DateString'], x['Measurement']), axis=1)
df_mlssub_20S_20N = df_mls_20S_20N[df_mls_20S_20N['Year'] < 2022] #previously 2022
df_mlssub_20S_20N = df_mlssub_20S_20N.filter(['Year', 'Month', 'H2O'])
df_mlsclim_20S_20N = df_mlssub_20S_20N.groupby(['Month'], as_index=False).mean()
df_mls_20S_20N['H2O (ppmv)'] = df_mls_20S_20N['H2O']
df_mls_20S_20N = df_mls_20S_20N.filter(['DaysSinceHT','Year', 'Month', 'Pressure', 'H2O (ppmv)'])
df_mls_ts_20S_20N = pd.merge(df_mls_20S_20N, df_mlsclim_20S_20N, how='left', on=['Month'])
df_mls_ts_20S_20N['H2O 20S - 20N anomaly'] =  df_mls_ts_20S_20N['H2O (ppmv)'] - df_mls_ts_20S_20N['H2O'] #mls recent timeseries - climatology (through end of 2021)
 
g1 = seaborn.relplot (x="DaysSinceHT", y="H2O 20S - 20N anomaly",  kind='line', color = 'blue', marker = '.',linewidth = 2,  # orient='x', color = 'lightsteelblue', 
         legend=False, data=df_mls_ts_20S_20N)
a  = g1.axes.flatten()
g2 = seaborn.lineplot(x="DaysSinceHT", y="H2O anomaly",   color = 'black', marker = '.',linewidth = 2,  # orient='x', color = 'lightsteelblue', 
        legend=False, data=df_traj, ax = a[0])
a[0].set_ylim([-1.0,1.0])
a[0].axvline(x=15, color = 'black', linestyle = '--') #test
a[0].axvline(x=837, color = 'black', linestyle = '--') #test
a[0].set_xlim([-300, 1100])
a[0].tick_params(axis='y', which='both', direction='out', length=4, left=True)
a[0].tick_params(axis='x', which='major', direction='out', length=4, bottom=True)
a[0].minorticks_on()

a[0].tick_params(axis='y', which='both', direction='out', length=4, left=True)
    # Find the x-locations for the years
year_indices = [i for i, label in enumerate(xticklabs1a) if "202" in label]
year_xticks = [xticks1a[i] for i in year_indices]

# Draw thick vertical lines for the years
for year_loc in year_xticks:
    a[0].axvline(x=year_loc, color='lightgray', linestyle='-', linewidth=2.0, zorder=0)

a[0].set_xticks(xticks1a)

a[0].set_xticklabels(xticklabs1a, rotation = 45, ha="right")
a[0].get_xticklabels()[9].set_color('blue') 
a[0].get_xticklabels()[21].set_color('blue')
a[0].get_xticklabels()[33].set_color('blue')
a[0].get_xticklabels()[45].set_color('blue')
a[0].set_xlabel('')
a[0].set_ylabel('Water Vapor \n Anomaly (ppmv)')
a[0].set(title=r"390 - 420 K or 83 hPa ")




#df_MLS_f1 = pd.merge_asof(df_MLS_f, df_ap, on = 'Pressure', by = ['Location', 'Month'], direction="forward")
df_MLS_f1 = pd.merge_asof(df_MLS_f, df_ap_mls, on = 'Pressure', by = ['Location', 'Month'], direction="backward")
MLS_Lau = df_MLS_f1[df_MLS_f1['Location'] == 'Lauder']
MLS_Lau = MLS_Lau[MLS_Lau['Month'] == 11]
MLS_Lau = MLS_Lau[MLS_Lau['Pressure'] < 180]
MLS_Reu = df_MLS_f1[df_MLS_f1['Location'] == 'Reunion']
MLS_Reu = MLS_Reu[MLS_Reu['Month'] == 3]
MLS_CR = df_MLS_f1[df_MLS_f1['Location'] == 'SanJose']
MLS_CR = MLS_CR[MLS_CR['Month'] == 8]
MLS_HI = df_MLS_f1[df_MLS_f1['Location'] == 'Hilo']
MLS_HI = MLS_HI[MLS_HI['Month'] == 10]
MLS_HI = MLS_HI[MLS_HI['Pressure'] < 150]
MLS_Bou = df_MLS_f1[df_MLS_f1['Location'] == 'Boulder']
MLS_Bou = MLS_Bou[MLS_Bou['Month'] == 1]
MLS_Bou = MLS_Bou[MLS_Bou['Pressure'] < 180]
MLS_AK = df_MLS_f1[df_MLS_f1['Location'] == 'Utqiagvik']
MLS_AK = MLS_AK[MLS_AK['Month'] == 8]
MLS_Ant = df_MLS_f1[df_MLS_f1['Location'] == 'Antarctica']
MLS_Ant = MLS_Ant[MLS_Ant['Month'] == 8]

df_MLS_f["Location"] = df_MLS_f["Location"].str.replace("Barrow", "Utqiagvik", case = False) 
df_MLS_f["Location"] = df_MLS_f["Location"].str.replace("San Jose", "SanJose", case = False)

df_ap1_Lau = df_ap1[df_ap1['Location'] == 'Lauder']
df_ap1_Lau = df_ap1_Lau[df_ap1_Lau['Month'] == 11]
df_ap1_CR = df_ap1[df_ap1['Location'] == 'SanJose']
df_ap1_CR = df_ap1_CR[df_ap1_CR['Month'] == 8]
df_ap1_HI = df_ap1[df_ap1['Location'] == 'Hilo']
df_ap1_HI = df_ap1_HI[df_ap1_HI['Month'] == 10]
df_ap1_Bou = df_ap1[df_ap1['Location'] == 'Boulder']
df_ap1_Bou = df_ap1_Bou[df_ap1_Bou['Month'] == 1]


#Figure 5
df_rs41=pd.read_csv('/Users/asher/Downloads/Lauder_RS41_June_v1.dat', delimiter = ',', dtype=None, low_memory=False)
df_rs41=df_rs41[df_rs41['Altitude Bin Average'] <= 10]
df_rs41=df_rs41[df_rs41['Altitude Bin Average'] >= 0.5]

    
seaborn.set(font_scale=1.5, style="ticks")
g = seaborn.relplot(x="Property", y="Altitude (km)", kind='line', orient='y', #marker = '.', 
        hue = 'Launch', hue_order= hueorder_w4, palette = palette1, col = 'Location',  col_order = ([ 'Lauder', 'SanJose', 'Hilo', 'Boulder']), 
        legend=False, data=df_w0, linewidth = 2, facet_kws={'sharey': True, 'sharex': False})

g.set(xscale='linear', yscale='linear')
g.set(ylim=[10, 30])

special_axes = 1
if special_axes == 1:


    
    a = g.axes.flatten()
    a[0].set_xlim([2, 10]) 
    a[0].set(xlabel="Water Vapor (ppmv)")
  
    a[0].errorbar(x= MLS_Lau['H2O (ppmv)'], y=MLS_Lau['Altitude (km)'], xerr = MLS_Lau['H2O (ppmv) 2sigma'], fmt = 'o', capsize = 5, color="gray")
    a[0].plot(df_ap1_Lau['H2O_ppmv'], df_ap1_Lau['Altitude (km)'], color ='black')
    #a[0].fill_betweenx(y=df_ap1_Lau['Altitude (km)'], x1=df_ap1_Lau['H2O_l'], x2 = df_ap1_Lau['H2O_u'], color="black", alpha=0.3)
    a[0].set_title("New Zealand 45S")
    a[0].axhline(12.375, linestyle = '--', color = 'black')
    a[0].tick_params(axis='y', which='both', direction='out', length=4, left=True)
    a[0].tick_params(axis='x', which='major', direction='out', length=4, bottom=True)
    
    # Add 'a.' to the first subplot
    a[0].text(x=0.8, y=0.9, s='a.', transform=a[0].transAxes, 
              fontsize=14, fontweight='bold', ha='left', va='top', 
              bbox=dict(boxstyle='square', facecolor='white', alpha=0.8))
    
    ax2 = a[0].twinx()
    ax2.set(ylim=[10, 30])
    ax2.set(yticks=[10, 15, 20, 25, 30])
    ax2.set_yticklabels(['325', '380', '480', '625', '800']) #, rotation = 45, ha="left")
    
    

    a[1].set_xlim([2, 10]) 
    a[1].set(xlabel="Water Vapor (ppmv)")
    a[1].errorbar(x= MLS_CR['H2O (ppmv)'], y=MLS_CR['Altitude (km)'], xerr = MLS_CR['H2O (ppmv) 2sigma'], fmt = 'o', capsize = 5, color="gray")

    a[1].plot(df_ap1_CR['H2O_ppmv'], df_ap1_CR['Altitude (km)'], color = 'black')
    a[1].axhline(15.702, linestyle = '--', color = 'black')
    #a[1].fill_betweenx(y=df_ap1_CR['Altitude (km)'], x1=df_ap1_CR['H2O_l'], x2 = df_ap1_CR['H2O_u'], color="red", alpha=0.3)
    a[1].set_title("Costa Rica 10N")
    a[1].tick_params(axis='y', which='both', direction='out', length=4, left=True)
    a[1].tick_params(axis='x', which='major', direction='out', length=4, bottom=True)
    
    # Add 'a.' to the first subplot
    a[1].text(x=0.8, y=0.9, s='b.', transform=a[1].transAxes, 
              fontsize=14, fontweight='bold', ha='left', va='top', 
              bbox=dict(boxstyle='square', facecolor='white', alpha=0.8))
    
    ax2 = a[1].twinx()
    ax2.set(ylim=[10, 30])
    ax2.set(yticks=[10, 15, 20, 25, 30])
    ax2.set_yticklabels(['345', '360', '460', '620', '800']) #, rotation = 45, ha="left")
    
    a[2].set_xlim([2, 10]) 
    a[2].set(xlabel="Water Vapor (ppmv)")
    a[2].errorbar(x= MLS_HI['H2O (ppmv)'], y=MLS_HI['Altitude (km)'], xerr = MLS_HI['H2O (ppmv) 2sigma'], fmt = 'o', capsize = 5, color="gray")
    a[2].plot(df_ap1_HI['H2O_ppmv'], df_ap1_HI['Altitude (km)'], color ='black')
    a[2].axhline(15.375, linestyle = '--', color = 'black')

    
    a[2].set_title("Hawaii 20N")
    a[2].tick_params(axis='y', which='both', direction='out', length=4, left=True)
    a[2].tick_params(axis='x', which='major', direction='out', length=4, bottom=True)
    
    # Add 'a.' to the first subplot
    a[2].text(x=0.8, y=0.9, s='c.', transform=a[2].transAxes, 
              fontsize=14, fontweight='bold', ha='left', va='top', 
              bbox=dict(boxstyle='square', facecolor='white', alpha=0.8))
    
    ax2 = a[2].twinx()
    ax2.set(ylim=[10, 30])
    ax2.set(yticks=[10, 15, 20, 25, 30])
    ax2.set_yticklabels(['340', '360', '470', '630', '800']) #, rotation = 45, ha="left")
    
    a[3].set_xlim([2, 10]) 
    a[3].set(xlabel="Water Vapor (ppmv)")
    a[3].errorbar(x= MLS_Bou['H2O (ppmv)'], y=MLS_Bou['Altitude (km)'], xerr = MLS_Bou['H2O (ppmv) 2sigma'], fmt = 'o', capsize = 5, color="gray")
    a[3].plot(df_ap1_Bou['H2O_ppmv'], df_ap1_Bou['Altitude (km)'], color ='black')
    a[3].axhline(9.626, linestyle = '--', color = 'black')
    a[3].set_title("Colorado 40N")
    a[3].tick_params(axis='y', which='both', direction='out', length=4, left=True)
    a[3].tick_params(axis='x', which='major', direction='out', length=4, bottom=True)
    
    # Add 'a.' to the first subplot
    a[3].text(x=0.8, y=0.9, s='d.', transform=a[3].transAxes, 
              fontsize=14, fontweight='bold', ha='left', va='top', 
              bbox=dict(boxstyle='square', facecolor='white', alpha=0.8))
    ax2 = a[3].twinx()
    ax2.set(ylim=[10, 30])
    ax2.set(yticks=[10, 15, 20, 25, 30])
    ax2.set_yticklabels(['320', '390', '485', '610', '800']) #, rotation = 45, ha="left")
    ax2.set(ylabel=r" ${\Theta}$ (K)")

    
plt.tight_layout()
plt.show()



#df_MLS

MLS_CR_0 = df_MLS_f1[df_MLS_f1['Location'] == 'SanJose']
MLS_CR_0 = MLS_CR_0[MLS_CR_0['Month'] == 6]
df_ap1_CR_0 = df_ap1[df_ap1['Location'] == 'SanJose']
df_ap1_CR_0 = df_ap1_CR_0[df_ap1_CR_0['Month'] == 6]


MLS_CR = df_MLS_f1[df_MLS_f1['Location'] == 'SanJose']
MLS_CR = MLS_CR[MLS_CR['Month'] == 9]
df_ap1_CR = df_ap1[df_ap1['Location'] == 'SanJose']
df_ap1_CR = df_ap1_CR[df_ap1_CR['Month'] == 9]

MLS_CR_b = df_MLS_f1[df_MLS_f1['Location'] == 'SanJose']
MLS_CR_b = MLS_CR_b[MLS_CR_b['Month'] == 10]
df_ap1_CR_b = df_ap1[df_ap1['Location'] == 'SanJose']
df_ap1_CR_b = df_ap1_CR_b[df_ap1_CR_b['Month'] == 10]


#Figure S1
seaborn.set(font_scale=1.5, style="ticks")
g = seaborn.relplot(x="Property", y="Altitude (km)", kind='line', orient='y', #marker = '.', 
        hue = 'Launch', hue_order= hueorder_w8, palette = palette1, row = 'Location',  row_order = ([ 'SanJose']), col = 'Launch', col_order = hueorder_w8, 
        legend=False, data=df_w0, linewidth = 2, facet_kws={'sharey': True, 'sharex': False})

g.set(xscale='linear', yscale='linear')
g.set(ylim=[10, 30])

special_axes = 1
if special_axes == 1:

    a = g.axes.flatten()

    a[0].set_xlim([2, 10]) 
    a[0].set(xlabel="Water Vapor (ppmv)")
    a[0].errorbar(x= MLS_CR_0['H2O (ppmv)'], y=MLS_CR_0['Altitude (km)'], xerr = MLS_CR_0['H2O (ppmv) 2sigma'], fmt = 'o', capsize = 5, color="gray")
    a[0].plot(df_ap1_CR_0['H2O_ppmv'], df_ap1_CR_0['Altitude (km)'], color = 'black')
    a[0].tick_params(axis='y', which='both', direction='out', length=4, left=True)
    a[0].tick_params(axis='x', which='major', direction='out', length=4, bottom=True)
    a[0].axhline(15.90, linestyle = '--', color = 'black') #EDIT!!
    a[0].set_title("Costa Rica 10N")
    
    # Add 'a.' to the first subplot
    a[0].text(x=0.8, y=0.9, s='a.', transform=a[0].transAxes, 
              fontsize=14, fontweight='bold', ha='left', va='top', 
              bbox=dict(boxstyle='square', facecolor='white', alpha=0.8))


    ax2 = a[0].twinx()
    ax2.set(ylim=[10, 30])
    ax2.set(yticks=[10, 15, 20, 25, 30])
    ax2.set_yticklabels(['', '', '', '', '']) #, rotation = 45, ha="left")

    a[1].set_xlim([2, 10]) 
    a[1].set(xlabel="Water Vapor (ppmv)")
    a[1].errorbar(x= MLS_CR['H2O (ppmv)'], y=MLS_CR['Altitude (km)'], xerr = MLS_CR['H2O (ppmv) 2sigma'], fmt = 'o', capsize = 5, color="gray")
    a[1].plot(df_ap1_CR['H2O_ppmv'], df_ap1_CR['Altitude (km)'], color = 'black')
    a[1].axhline(15.346, linestyle = '--', color = 'black') #EDIT!!
    a[1].tick_params(axis='y', which='both', direction='out', length=4, left=True)
    a[1].tick_params(axis='x', which='major', direction='out', length=4, bottom=True)
    a[1].set_title("Costa Rica 10N")
    # Add 'a.' to the first subplot
    a[1].text(x=0.8, y=0.9, s='b.', transform=a[1].transAxes, 
              fontsize=14, fontweight='bold', ha='left', va='top', 
              bbox=dict(boxstyle='square', facecolor='white', alpha=0.8))
    
    ax3 = a[1].twinx()
    ax3.set(ylim=[10, 30])
    ax3.set(yticks=[10, 15, 20, 25, 30])
    ax3.set_yticklabels(['', '', '', '', '']) #, rotation = 45, ha="left")
    
    a[2].set_xlim([2, 10]) 

    a[2].set(xlabel="Water Vapor (ppmv)")
    a[2].errorbar(x= MLS_CR_b['H2O (ppmv)'], y=MLS_CR_b['Altitude (km)'], xerr = MLS_CR_b['H2O (ppmv) 2sigma'], fmt = 'o', capsize = 5, color="gray")
    a[2].plot(df_ap1_CR_b['H2O_ppmv'], df_ap1_CR_b['Altitude (km)'], color = 'black')
    a[2].axhline(16.799, linestyle = '--', color = 'black') #EDIT!!
    a[2].tick_params(axis='y', which='both', direction='out', length=4, left=True)
    a[2].tick_params(axis='x', which='major', direction='out', length=4, bottom=True)
    a[2].set_title("Costa Rica 10N")
    
    # Add 'a.' to the first subplot
    a[2].text(x=0.8, y=0.9, s='c.', transform=a[2].transAxes, 
              fontsize=14, fontweight='bold', ha='left', va='top', 
              bbox=dict(boxstyle='square', facecolor='white', alpha=0.8))
    
    ax4 = a[2].twinx()
    ax4.set(ylim=[10, 30])
    ax4.set(yticks=[10, 15, 20, 25, 30])
    ax4.set_yticklabels(['345', '360', '460', '620', '800']) #, rotation = 45, ha="left")
    ax4.set(ylabel=r" ${\Theta}$ (K)")
    




