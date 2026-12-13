from logging import error
import numpy as np
# from scipy.signal import convolve2d,correlate2d
# from .convolutions import addition_convolution
from cv2 import filter2D
# from line_profiler import profile
# from numba import njit, prange
import moderngl
import sys
import os

###Remark : pyqt6 needed only for matplotlib show, maybe not necessary for pygame !

# Utility function for pyinstaller
def get_resource_path(relative_path):
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    else:
        base_path = os.path.abspath("..")

    return os.path.normpath(os.path.join(base_path, relative_path))

def get_frontier(solid):
    # Calculate all the points at the frontier of the solid
    # Frontier = at least one neighbour point is not solid (including diagonals)
    # Bulk is the solid minus the frontier
    kernel = np.ones([3, 3], dtype = np.float32)
    temp = conv(solid.astype(np.float32), kernel)
    frontier = np.bitwise_and(solid, temp < 8)
    bulk = np.bitwise_and(solid, np.bitwise_not(frontier))

    return frontier, bulk

def remove_single_points(solid):
    # Remove point with no enough neighbours
    # Point needs at least 2 consecutive neighbors to be OK
    kernel = np.array([[1, 1, 0],[0, 0, 0],[0, 0, 0]], dtype = np.float32)
    temp = conv(solid, kernel)
    temp2 = temp>=2

    kernels= [np.array([[0, 1, 1], [0, 0, 0], [0, 0, 0]], dtype = np.float32), np.array([[0, 0, 1], [0, 0, 1], [0, 0, 0]], dtype = np.float32),
              np.array([[0, 0, 0], [0, 0, 1], [0, 0, 1]], dtype = np.float32), np.array([[0, 0, 0], [0, 0, 0], [0, 1, 1]], dtype = np.float32),
              np.array([[0, 0, 0], [0, 0, 0], [1, 1, 0]], dtype = np.float32), np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0]], dtype = np.float32),
              np.array([[1, 0, 0], [1, 0, 0], [0, 0, 0]], dtype = np.float32)]

    for kernel in kernels:
        temp = conv(solid, kernel)
        temp2 = np.bitwise_or(temp>=2,temp2)

    solid = temp2

    return solid

def calc_normal(solid):
    # Calculate the normals to the solid boundaries on nodes
    kernelx = np.zeros([3, 3], dtype = np.float32)
    kernelx[2, 1] = -1
    kernelx[0, 1] = 1
    kernely = np.zeros([3, 3], dtype = np.float32)
    kernely[1, 2] = -1
    kernely[1, 0] = 1

    nx = conv(solid.astype(np.float32), kernelx)
    ny = conv(solid.astype(np.float32), kernely)
    n = np.sqrt(nx ** 2 + ny ** 2)
    ok = n > 0
    nx[ok] = nx[ok] / n[ok]
    ny[ok] = ny[ok] / n[ok]
    return nx, ny

def interp_stress(xq,yq,xnodes,ynodes,sxx_x,sxy_x,syy_y,sxy_y):
    from scipy.interpolate import interpn
    # x_nodes,ynodes are vectors
    lm = xnodes[1] - xnodes[0]


    x_x = xnodes + lm/2
    y_x = ynodes
    y_y = ynodes +lm/2
    x_y = xnodes

    sxx = interpn((x_x,y_x),sxx_x,(xq,yq),bounds_error=False)
    syy = interpn((x_y, y_y), syy_y, (xq, yq),bounds_error=False)
    sxy = 1/2 * (interpn((x_x, y_x), sxy_x, (xq, yq),bounds_error=False) +
                 interpn((x_y, y_y), sxy_y, (xq, yq),bounds_error=False))

    return sxx,syy,sxy

def conv22(matrix,kernel):
    #COnvolution for 2*2 kernel with specific anchor
    return filter2D(matrix,-1,kernel,anchor=(0,0))

def conv(matrix,kernel):
    #Convolution for kernels others than 2*2
    return filter2D(matrix,-1,kernel,anchor=(-1,-1))

def conv_big(matrix, kernel):
    if kernel.shape == (2,2):
        anch = (0,0)
    else:
        anch = (-1,-1)
    return filter2D(matrix,-1,kernel,anchor=anch)

"""
Njit functions unused in game

@njit(parallel=True, fastmath=True)
def nfi_calc_stress(
    uxt, uyt, # h*w float32 matrices
    sxx_x_old, sxy_x_old, syy_y_old, sxy_y_old, # h*w float32 matrices
    lm , #  float32 const
    isddx1, # h*w bool matrix
    isddx2,# h*w bool matrix
    isddy1,# h*w bool matrix
    isddy2,# h*w bool matrix
    coef,#  float32 const
    elas_lambda_ratio,#  float32 const
    y_frontier_def,# h*w bool matrix
    x_frontier_def,# h*w bool matrix
    x_frontier_def_s,# h*w bool matrix
    y_frontier_def_s,# h*w bool matrix
    isstress_x_edge_l2m,# h*w float32 matrix
    isstress_y_edge_l2m,# h*w float32 matrix
    isstress_x_edge_2m,# h*w float32 matrix
    isstress_y_edge_2m,# h*w float32 matrix
    visco_fact_1,  #  float32 const# (1 - np.exp(-self.explicit_a * self.dt)) / self.explicit_a
    visco_fact_2 ##  float32 const #np.exp(-self.explicit_a * self.dt)
):
    #equivalent to self.calc_stress + viscoelastic explicit : need to do all in one loop

    h, w = uxt.shape
    # Sorties
    exx_x = np.zeros((h, w), dtype=np.float32)
    exy_x = np.zeros((h, w), dtype=np.float32)
    eyy_y = np.zeros((h, w), dtype=np.float32)
    exy_y = np.zeros((h, w), dtype=np.float32)


    # ---  DEFORMATIONS---
    def calc_def(i,j):
        # Implémentation directe des noyaux avec anchor (0,0)
        # ddx1: [[-1], [1]] -> m[i+1, j] - m[i, j]
        # ddx2: [[0, -1], [0, 1]] -> m[i+1, j+1] - m[i, j+1]
        # ddy1: [[-1, 1]] -> m[i, j+1] - m[i, j]
        # ddy2: [[0, 0], [-1, 1]] -> m[i+1, j+1] - m[i+1, j]

        _exx = 0.0
        _eyy = 0.0
        _exy = 0.0
        _eyx = 0.0

        if isddx1[i, j]:
            _exx += (uxt[i + 1, j] - uxt[i, j])
            _eyx += (uyt[i + 1, j] - uyt[i, j])
        if isddx2[i, j]:
            _exx += (uxt[i + 1, j + 1] - uxt[i, j + 1])
            _eyx += (uyt[i + 1, j + 1] - uyt[i, j + 1])
        if isddy1[i, j]:
            _eyy += (uyt[i, j + 1] - uyt[i, j])
            _exy += (uxt[i, j + 1] - uxt[i, j])
        if isddy2[i, j]:
            _exy += (uxt[i + 1, j + 1] - uxt[i + 1, j])
            _eyy += (uyt[i + 1, j + 1] - uyt[i + 1, j])

        _exx /= 2 * lm
        _eyy /= 2 * lm
        _exy /= 4 * lm
        _eyx /= 4 * lm

        # Application des masques de frontière
        if y_frontier_def[i, j]:
            _exx += _exx
            _eyx += _eyx
        if x_frontier_def[i, j]:
            _eyy += _eyy
            _exy += _exy

        if x_frontier_def_s[i, j]:
            _exx = coef * _eyy
            _eyx = -_exy
        if y_frontier_def_s[i, j]:
            _eyy = coef * _exx
            _exy = -_eyx

        return _exx, _eyy, _exy, _eyx

    # --- stress loop---
    for i in prange(h - 2):
        for j in range(w - 2):
            # Noyaux de moyenne : meanx = [[1],[1]] / meany = [[1,1]]
            # conv(m, meany) -> m[i, j] + m[i, j+1]
            # conv(m, meanx) -> m[i, j] + m[i+1, j]

            _duxdx2 = 0
            _duxdy2 = 0
            _duydx2 = 0
            _duydy2 = 0

            # Recalcul des du (pour éviter de stocker 4 matrices de plus)
            if isddx2[i,j]:
                _duxdx2 += (uxt[i + 1, j + 1] - uxt[i, j + 1]) / 2 / lm
                _duydx2 += (uyt[i + 1, j + 1] - uyt[i, j + 1]) / 4 / lm
            if isddy2[i,j]:
                _duxdy2 += (uxt[i + 1, j + 1] - uxt[i + 1, j]) / 4 / lm
                _duydy2 += (uyt[i + 1, j + 1] - uyt[i + 1, j]) / 2 / lm

            exx00, eyy00, exy00, eyx00 = calc_def(i,j)
            exx01, eyy01, exy01, eyx01 = calc_def(i, j+1)

            # exx_x = conv(exx + (2*ratio)*eyy, meany/4) + duxdx2
            temp = exx00 + exx01 + (2.0 * elas_lambda_ratio) * (eyy00 + eyy01)
            exx_x[i, j] = (temp / 4.0 + _duxdx2) * isstress_x_edge_l2m[i, j]

            # exy_x = conv(2*exy + eyx, meany/4) + duydx2
            temp = 2.0 * ( exy00 + exy01 ) + eyx00 + eyx01
            exy_x[i, j] = (temp / 4.0 + _duydx2) * isstress_x_edge_2m[i, j]

            exx10, eyy10, exy10, eyx10 = calc_def(i+1, j)

            # eyy_y = conv(eyy + (2*ratio)*exx, meanx/4) + duydy2
            temp = eyy00 + eyy10 + (2.0 * elas_lambda_ratio) * (exx00 + exx10)
            eyy_y[i, j] = (temp / 4.0 + _duydy2) * isstress_y_edge_l2m[i, j]

            # exy_y = conv(exy + 2*eyx, meanx/4) + duxdy2
            temp = exy00 + exy10 + 2.0 * (eyx00 + eyx10)
            exy_y[i, j] = (temp / 4.0 + _duxdy2) * isstress_y_edge_2m[i, j]

            #Update viscoelastic values
            #Stress update for viscoelasticity
            exx_x[i, j] *= visco_fact_1
            exy_x[i, j] *= visco_fact_1
            eyy_y[i, j] *= visco_fact_1
            exy_y[i, j] *= visco_fact_1

            exx_x[i, j] += sxx_x_old[i, j] * visco_fact_2
            exy_x[i, j] += sxy_x_old[i, j] * visco_fact_2
            eyy_y[i, j] += syy_y_old[i, j] * visco_fact_2
            exy_y[i, j] += sxy_y_old[i, j] * visco_fact_2

            sxx_x_old[i, j] = exx_x[i, j]
            sxy_x_old[i, j] = exy_x[i, j]
            syy_y_old[i, j] = eyy_y[i, j]
            sxy_y_old[i, j] = exy_y[i, j]

    return exx_x, exy_x, eyy_y, exy_y

@njit(parallel=True, fastmath=True)
def explicit_step(
    ux,# h*w float32 matrix
    uy,# h*w float32 matrix
    vx,# h*w float32 matrix
    vy,# h*w float32 matrix
    sxx_x_old, sxy_x_old, syy_y_old, sxy_y_old,# h*w float32 matrices
    lm , #float32 const
    isddx1,# h*w bool matrix
    isddx2,# h*w bool matrix
    isddy1,# h*w bool matrix
    isddy2,# h*w bool matrix
    coef, #flaot32 const
    elas_lambda_ratio,#float32 const
    y_frontier_def,# h*w bool matrix
    x_frontier_def,# h*w bool matrix
    x_frontier_def_s,# h*w bool matrix
    y_frontier_def_s,# h*w bool matrix
    isstress_x_edge_l2m,# h*w float32 matrix
    isstress_y_edge_l2m,# h*w float32 matrix
    isstress_x_edge_2m,# h*w float32 matrix
    isstress_y_edge_2m,# h*w float32 matrix
    solid_not_uimp,# h*w bool matrix
    explicit_b,#float32 const
    G0,#float32 const
    visco_fact_1,#float32 const#(1 - np.exp(-self.explicit_a * self.dt)) / self.explicit_a
    visco_fact_2,#float32 const#exp(-explicit_a *a_dt)
    bx,by,# h*w float32 matrices
    dt_by_vol_mass,#float32 const
    damping_eff,#float32 const
        dt,#float32 const
    ):


    # calc_stress_explicit(self):
    #######
    # Calculating stress for a Standard Linear Solid (Zener)
    # Viscoelastic parameters G0/G1/Eta1 normalized so that the long term response
    # is the same as the elastic response

    # Numba version
    sxx_x, sxy_x, syy_y, sxy_y = nfi_calc_stress(
        explicit_b * ux + G0 * vx,
        explicit_b * uy + G0 * vy,
        sxx_x_old, sxy_x_old, syy_y_old, sxy_y_old,
        lm,
        isddx1,
        isddx2,
        isddy1,
        isddy2,
        coef,
        elas_lambda_ratio,
        y_frontier_def,
        x_frontier_def,
        x_frontier_def_s,
        y_frontier_def_s,
        isstress_x_edge_l2m,
        isstress_y_edge_l2m,
        isstress_x_edge_2m,
        isstress_y_edge_2m,
        visco_fact_1,
        visco_fact_2
    )


    ###########################
    # Update stress with viscoelastic explicit behaviour and
    #Calculate stress divergence from stress values on edges
    # and update speed and position
    ###########################
    h, w = ux.shape

    for i in prange(1, h):
        for j in range(1, w):

            #stress divergence calculation
            c_sxx_dx = - sxx_x[i - 1, j - 1] + sxx_x[i, j - 1]
            c_sxy_dx = - sxy_x[i - 1, j - 1] + sxy_x[i, j - 1]
            c_sxy_dy = - sxy_y[i - 1, j - 1] + sxy_y[i - 1, j]
            c_syy_dy = - syy_y[i - 1, j - 1] + syy_y[i - 1, j]

            m = solid_not_uimp[i, j] / lm
            a_u_x = (c_sxx_dx + c_sxy_dy) * m
            a_u_y = (c_syy_dy + c_sxy_dx) * m

            #Update speed and position from acceleration

            dvx = ( a_u_x - bx[i, j] - damping_eff * vx[i, j]) #dvx = acc_x * dt
            dvy = ( a_u_y - by[i, j] - damping_eff * vy[i,j])

            dvx *= dt_by_vol_mass
            dvy *= dt_by_vol_mass

            vx[i, j] += dvx
            vy[i, j] += dvy

            ux[i, j] += vx[i, j] * dt
            uy[i, j] += vy[i, j] * dt

    return (ux, uy, vx, vy, sxx_x_old,
            sxy_x_old, syy_y_old, sxy_y_old)



"""

class ElasticProblem:
    """
    :param solid: Bool 2d matrix containing the position of the solid on the grid (1 if solid, 0 if not)
    :param elas_lambda
    :param elas_mu : Lamé elastic coefficients
    :param lm : pixel length
    :param ux_imp : 2d matrix of imposed displacements in the x direction. np.Nan where no displacement is imposed
    :param uy_imp : 2d matrix of imposed displacements in the y direction np.Nan where no displacement is imposed
    :**kwarg px_bound : 2d matrix of imposed stress on solid boundary in the x direction (sig.n = (px_bound,py_bound))
    :**kwarg py_bound : 2d matrix of imposed stress on solid boundary in the y direction (default 0)
    :**kwarg fx_imp : 2d matrix of imposed volumic forces in the x direction
    :**kwarg fy_imp : 2d matrix of imposed volumic forces in the y direction (default 0)
    :**kwarg max_iter : maximum number of Conjugate Gradient iterations, default 20
    :**kwarg max_res : maximum (non dimensional) residual convergence tolerance, default 1e-6
    :**kwarg kernel_type: plane_strain, plane_stress or 2daxi (only plane strain available now)
    :**kwarg ux: Initial guess for x displacements (2d numpy matrix, same size as solid)
    :**kwarg uy: Initial guess for y displacements (2d numpy matrix, same size as solid)
    :**kwarg precond : bool : whhether preconditioning should be used (implicit computation only)
    :**kwarg precond_type =  str : type of preconditioning matrix to be used
    :**kwarg precond_n = int : size of preconditioning matrix
    :**kwarg is_explicit = bool : True for Explicit computation, False for implicit computation
    :**kwarg vol_mass = volumic mass for explicit computation
    :**kwarg dt = np.float32(kwargs.get('dt', 1))
    :**kwarg vx :2d matrix of initial x speed
    :**kwarg vy : 2d matrix of initial y speed
    :**kwarg sxx_x_old : 2d matrix of initial xx stress on x edges
    :**kwarg syy_x_old : 2d matrix of initial yy stress on x edges
    :**kwarg sxy_x_old : 2d matrix of initial xy stress on x edges
    :**kwarg sxx_y_old : 2d matrix of initial xx stress on y edges
    :**kwarg syy_y_old : 2d matrix of initial yy stress on y edges
    :**kwarg sxy_y_old : 2d matrix of initial xy stress on y edges
    :**kwarg self.ratio : float : ration between low frequency and high frequency viscoelastic modulus.
         Must be between 0 and 1. 0.999 for pure elasticity with almost no dissipation
    :**kwarg tau : float : characteristic time of the viscoelastic Zener branch in seconds
    axx: kernel _x_x for div(sigma)
    axy: kernel _x_y for div(sigma)
    ayy: kernel _y_y for div(sigma)
    frontier : 2D bool matrix of frontier position
    bulk  :2d bool matrix of bulk position
    nx/ny : normals to the frontier of the solid
    """
    def __init__(self,solid,elas_lambda,elas_mu,lm,
                 ux_imp,uy_imp, **kwargs):
        self.solid=solid
        self.elas_lambda = np.float32(elas_lambda)
        self.elas_mu = np.float32(elas_mu)
        self.lm = np.float32(lm)
        self.ux_imp = np.float32(ux_imp)
        self.uy_imp = np.float32(uy_imp)
        # Copies of the initial level, used by reset(to_initial=True)
        self.solid_init = np.array(solid, dtype=bool)
        self.ux_imp_init = self.ux_imp.copy()
        self.uy_imp_init = self.uy_imp.copy()
        for var in ['px_bound','py_bound','fx_imp','fy_imp']:
            setattr(self,var,kwargs.get(var,np.zeros(solid.shape, dtype=np.float32)))

        self.max_iter = np.float32(kwargs.get('max_iter',200))
        self.max_res = np.float32(kwargs.get('max_res', 1e-6))
        for var in  ['ux','uy']:
            setattr(self,var, np.zeros(solid.shape, dtype=np.float32))
        self.kernel_type = 'plane strain'
        (self.ddx1,self.ddx2,self.ddy1,self.ddy2,self.meanx,self.meany,
         self.ddxx,self.ddyy) =\
            self.def_kernel()
        self.frontier, self.bulk = get_frontier(self.solid)

        self.is_uimp = np.bitwise_and(np.bitwise_not(np.isnan(self.ux_imp)),
                                      np.bitwise_not(np.isnan(self.uy_imp)))
        self.is_uimp = np.bitwise_and(self.is_uimp, self.solid)

        self.solid_not_uimp = np.float32(np.bitwise_and(np.bitwise_not(self.is_uimp), self.solid))

        self.x_frontier_edge = conv22(self.solid.astype(np.float32),self.ddx2) != 0
        self.y_frontier_edge = conv22(self.solid.astype(np.float32), self.ddy2) != 0

        self.not_solid_x_edge = conv22(self.solid.astype(np.float32), self.ddx2**2) == 0
        self.not_solid_y_edge = conv22(self.solid.astype(np.float32), self.ddy2**2) == 0

        self.isstress_x_edge = np.float32(np.bitwise_and(np.bitwise_not(self.x_frontier_edge),
                                              np.bitwise_not(self.not_solid_x_edge)))
        self.isstress_y_edge = np.float32(np.bitwise_and(np.bitwise_not(self.y_frontier_edge),
                                              np.bitwise_not(self.not_solid_y_edge)))


        tempisddx1 = conv22(self.solid.astype(np.float32), self.ddx1) != 0
        self.x_frontier_def = np.bitwise_or(tempisddx1,
                                                self.x_frontier_edge)
        tempisddy1 = conv22(self.solid.astype(np.float32), self.ddy1) != 0
        self.y_frontier_def = np.bitwise_or(tempisddy1,
                                                self.y_frontier_edge)
        ## we could define only in_corner instead of corner for best performance...
        self.corner_def = np.bitwise_and(self.y_frontier_def, self.x_frontier_def)

        self.isddx1 = conv22(self.solid.astype(np.float32), self.ddx1 ** 2) == 2
        self.isddx2 = conv22(self.solid.astype(np.float32), self.ddx2 ** 2) == 2
        self.isddy1 = conv22(self.solid.astype(np.float32), self.ddy1 ** 2) == 2
        self.isddy2 = conv22(self.solid.astype(np.float32), self.ddy2 ** 2) == 2

        self.frontier_def = np.bitwise_or(np.bitwise_not(self.isddx1),
                                             np.bitwise_not(self.isddx2))
        self.isddx1b = self.isddx1.copy()
        self.isddx2b = self.isddx2.copy()
        self.isddy1b = self.isddy1.copy()
        self.isddy2b = self.isddy2.copy()#todo clean

        self.isddx1 = np.float32(self.isddx1)
        self.isddx2 = np.float32(self.isddx2)
        self.isddy1 = np.float32(self.isddy1)
        self.isddy2 = np.float32(self.isddy2)

        self.coef = - self.elas_lambda / (self.elas_lambda + 2*self.elas_mu) #Correction coef for plane strain
        # frontiers without corners :
        self.x_frontier_def_sb = np.bitwise_and(self.x_frontier_def, np.bitwise_not(self.corner_def))
        self.y_frontier_def_sb = np.bitwise_and(self.y_frontier_def, np.bitwise_not(self.corner_def))
        #Preconditioning options
        self.precond = kwargs.get('precond',False)
        self.precond_type = kwargs.get('precond_type','formula')
        self.precond_n = np.float32(kwargs.get('precond_n',15))
        self.precond_xx, self.precond_xy, self.precond_yy, self.precond_yx = self.def_precond()

        self.x_frontier_defb = self.x_frontier_def.copy()#TODO clean
        self.y_frontier_defb = self.y_frontier_def.copy()
        self.x_frontier_def = np.where(self.x_frontier_def)
        self.y_frontier_def = np.where(self.y_frontier_def)
        self.x_frontier_def_s = np.where(self.x_frontier_def_sb)#todo clean
        self.y_frontier_def_s = np.where(self.y_frontier_def_sb)

        self.isstress_x_edge_lambda_2mu = self.isstress_x_edge * (self.elas_lambda + 2 * self.elas_mu)
        self.isstress_y_edge_lambda_2mu = self.isstress_y_edge * (self.elas_lambda + 2 * self.elas_mu)
        self.isstress_x_edge_2mu = self.isstress_x_edge *  2 * self.elas_mu
        self.isstress_y_edge_2mu = self.isstress_y_edge *  2 * self.elas_mu
        self.elas_lambda_ratio = self.elas_lambda / (self.elas_lambda + 2 * self.elas_mu)
        self.meanx_4 = self.meanx / 4
        self.meany_4 = self.meany / 4
        self.ddx1_2lm = self.ddx1 / 2 / lm
        self.ddx1_4lm = self.ddx1 / 4 / lm
        self.ddx2_2lm = self.ddx2 / 2 / lm
        self.ddx2_4lm = self.ddx2 / 4 / lm
        self.ddy1_2lm = self.ddy1 / 2 / lm
        self.ddy1_4lm = self.ddy1 / 4 / lm
        self.ddy2_2lm = self.ddy2 / 2 / lm
        self.ddy2_4lm = self.ddy2 / 4 / lm

        self.is_explicit = kwargs.get('is_explicit',False)
        if self.is_explicit:
            self.vol_mass = np.float32(kwargs.get('vol_mass', 1))
            self.dt = np.float32(kwargs.get('dt', 1))
            self.damping = np.float32(kwargs.get('damping', 0))
            self.bx, self.by = self.calc_b()
            for var in ['vx', 'vy', 'sxx_x_old', 'syy_x_old', 'sxy_x_old',
                 'sxx_y_old', 'syy_y_old', 'sxy_y_old']:
                setattr(self, var, kwargs.get(var, np.zeros(self.solid.shape, dtype = np.float32)))

            self.damping_eff = self.damping  # Effective damping for volumetric force computation
            self.ratio = np.float32(kwargs.get('ratio', 0.99) ) # must be between 0 and 1
            if (self.ratio >= 1) or (self.ratio <= 0):
                print('Error : Ratio must be strictly between 0 and 1')
            self.tau = np.float32(kwargs.get('tau', 1))

            self.G0 = 1 / self.ratio
            self.G1 = 1 / (1 - self.ratio)
            self.eta1 = self.tau * (self.G1 + self.G0)

            self.explicit_a = (self.G1 + self.G0) / self.eta1
            self.explicit_b = (self.G1 * self.G0) / self.eta1

            #Calculate sound speed for check
            E = self.elas_mu * (3 * self.elas_lambda + 2 * self.elas_mu) / (self.elas_lambda + self.elas_mu)
            nu = self.elas_lambda / 2 / (self.elas_lambda + self.elas_mu)
            self.c_p = np.sqrt(E / self.ratio * (1 - nu) / (self.vol_mass * (1 + nu) * (1 - 2 * nu)))
            self.c_s = np.sqrt(E / self.ratio / (2 * (1 + nu)) / self.vol_mass)
            if self.c_p * self.dt / self.lm >1:
                print('Warning : Max Sound speed * dt / lm for Compression > 1 : ' + str(self.c_p * self.dt / self.lm))
            if self.c_s * self.dt / self.lm> 1:
                print('Warning : Max Sound speed * dt / lm for Shear > 1 : ' + str(self.c_s * self.dt / self.lm))

            #####   Init of GPU explicit step
            #Read GLSL files
            file_path = get_resource_path(os.path.join('sample', 'calc_stress.glsl'))
            with open(file_path, 'r') as file:
                source_code_stress = file.read()
            file_path = get_resource_path(os.path.join('sample', 'update_physics.glsl'))
            with open(file_path, 'r') as file:
                source_code_update = file.read()

            #Create context and buffers
            # self.ctx = kwargs.get('gl_context', moderngl.create_standalone_context())
            if 'gl_context' in kwargs.keys():
                self.ctx = kwargs['gl_context']
            else:
                self.ctx = moderngl.create_standalone_context()
            # --- stacking necessary data for storage into textures
            data_pos_vel = np.stack([self.ux, self.uy, self.vx, self.vy], axis=-1).astype('f4')

            # Texture Stress : R=sxx, G=sxy_x, B=syy, A=sxy_y
            data_stress = np.stack([self.sxx_x_old, self.sxy_x_old, self.syy_y_old, self.sxy_y_old], axis=-1).astype(
                'f4')

            # External forces texture
            data_ext = np.stack([self.bx, self.by], axis=-1).astype('f4')

            # --- Creating Textures for efficient GPU memory buffers ---
            self.tex_pos_vel = self.ctx.texture(self.solid.shape[::-1], 4, data=data_pos_vel.tobytes(), dtype='f4')
            self.tex_pos_vel.filter = (moderngl.NEAREST, moderngl.NEAREST)

            self.tex_stress_old = self.ctx.texture(self.solid.shape[::-1], 4, data=data_stress.tobytes(), dtype='f4')
            self.tex_ext = self.ctx.texture(self.solid.shape[::-1], 2, data=data_ext.tobytes(), dtype='f4')

            data_masks = np.stack([self.solid, self.solid_not_uimp], axis=-1)
            data_masks = (255*data_masks).astype('u1')

            self.tex_masks = self.ctx.texture(self.solid.shape[::-1], 2, data=data_masks.tobytes(), dtype='f1')
            self.tex_masks.filter = (moderngl.NEAREST, moderngl.NEAREST)

            # --- Compilation & Uniforms declaration ---
            self.calc_stress_gpu = self.ctx.compute_shader(source_code_stress)
            self.update_pos_gpu = self.ctx.compute_shader(source_code_update)

            for prog in [self.calc_stress_gpu, self.update_pos_gpu]:
                prog['width'] = self.solid.shape[1]
                prog['height'] = self.solid.shape[0]
                prog['lm'].value = self.lm

            self.calc_stress_gpu['coef'] = self.coef
            self.calc_stress_gpu['elas_lambda_ratio'] = self.elas_lambda_ratio
            self.calc_stress_gpu['explicit_b'] = self.explicit_b
            self.calc_stress_gpu['G0'] = self.G0
            self.calc_stress_gpu['visco_fact_1'] = (1 - np.exp(-self.explicit_a * self.dt)) / self.explicit_a
            self.calc_stress_gpu['visco_fact_2'] = np.exp(-self.explicit_a * self.dt)
            self.calc_stress_gpu['elas_lambda_2mu'] = self.elas_lambda + 2 * self.elas_mu
            self.calc_stress_gpu['elas_2mu'] = 2 * self.elas_mu

            self.update_pos_gpu['dt_by_vol_mass'] = self.dt / self.vol_mass
            self.update_pos_gpu['damping_eff'] = self.damping_eff
            self.update_pos_gpu['dt'].value = self.dt

            # --- Binding to buffers ---
            self.tex_pos_vel.bind_to_image(0, read=True, write=True)
            self.tex_stress_old.bind_to_image(2, read=True, write=True)
            self.tex_ext.bind_to_image(4, read=True, write=True)
            self.tex_masks.bind_to_image(5, read=True, write=True)

            #gpu thread group sizes
            self.gx = int(np.ceil(self.solid.shape[1] / 16))
            self.gy = int(np.ceil(self.solid.shape[0] / 16))

    def def_kernel(self):
        if self.kernel_type=='plane strain':

            #Mesh cell center def matrix
            # epsilon_xx = ddx * ux / (2 lm)
            # epsilon_yy = ddy * uy / (2 lm)
            # epsilon_xy = (ddy * ux + ddx * uy) / (4 lm)
            ddx1 = np.array([[-1,], [1,]], dtype=np.float32)
            ddx2 = np.array([[0, -1], [0, 1]], dtype=np.float32)
            ddy1 = np.array([[-1,1],], dtype=np.float32)
            ddy2 = np.array([[0, 0], [-1, 1]], dtype=np.float32)

            meanx = np.array([[1,], [1,]], dtype=np.float32)
            meany = np.transpose(meanx)

            # Could be made into 2*1 matrices with the appropriate anchor in convolution, but it does not seem like
            # it would be faster
            ddxx = np.array([[-1, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=np.float32)
            ddyy = np.transpose(ddxx)
        else:
            raise ValueError("Only \'plane strain\' is available")
        return ddx1,ddx2,ddy1,ddy2,meanx,meany,ddxx,ddyy

    def mod_solid(self,ix,iy,state, draw_fixed, size):
        #Function to modify the solid
        # It means re initialising many things : all boundary conditions

        #start by making sure the variables are OK to write on
        self.ctx.finish()
        (nx, ny) = self.solid.shape
        ix = min(ix,nx-size -1)
        ix = max(1, ix)
        iy = min(iy,ny-size - 1)
        iy = max(1, iy)

        if state > 0 and not draw_fixed:
            sol = self.solid[ix:(ix+size),iy:(iy+size)]
            # if any of the 4 points is already solid, init speed and position of the other points
            # with the average values from the already solid part
            # Else, take the average values of the surrounding points if there are any
            if np.sum(sol)>0:
                sol_solid =  np.where(sol)
                sol_mod = np.where(np.bitwise_not(sol))
                ux = self.ux[ix:(ix+size),iy:(iy+size)]
                uy = self.uy[ix:(ix+size),iy:(iy+size)]
                vx = self.ux[ix:(ix+size),iy:(iy+size)]
                vy = self.uy[ix:(ix+size),iy:(iy+size)]
                ux[sol_mod] = np.mean(ux[sol_solid])
                uy[sol_mod] = np.mean(uy[sol_solid])
                vx[sol_mod] = np.mean(vx[sol_solid])
                vy[sol_mod] = np.mean(vy[sol_solid])
                self.ux[ix:(ix + size), iy:(iy + size)] = ux
                self.uy[ix:(ix + size), iy:(iy + size)] = uy
                self.ux[ix:(ix + size), iy:(iy + size)] = vx
                self.uy[ix:(ix + size), iy:(iy + size)] = vy
            else:
                ixm = max(ix-1,0)
                ixp = min(ix+size,nx-size - 1)
                iym = max(iy - 1, 0)
                iyp = min(iy + size, ny - size - 1)
                tour = np.zeros(self.solid.shape, dtype=np.bool)
                tour[ixm, iy:(iy+size)] = True
                tour[ixp, iy:(iy+size)] = True
                tour[ix:(ix+size), iym] = True
                tour[ix:(ix+size), iyp] = True
                tour = np.where(tour) #TODO optimize !!
                nsolid = np.sum(self.solid[tour].astype(np.float32))
                if nsolid>0:
                    self.ux[ix:(ix + size), iy:(iy + size)] = np.sum(self.ux[tour]) / nsolid
                    self.uy[ix:(ix + size), iy:(iy + size)] = np.sum(self.uy[tour]) / nsolid
                    self.vx[ix:(ix + size), iy:(iy + size)] = np.sum(self.vx[tour]) / nsolid
                    self.vy[ix:(ix + size), iy:(iy + size)] = np.sum(self.vy[tour]) / nsolid
            self.solid[ix:(ix + size), iy:(iy + size)] = True
        elif state >0 and draw_fixed:
            self.solid[ix:(ix + size), iy:(iy + size)] = True
            self.ux[ix:(ix + size), iy:(iy + size)] = 0
            self.uy[ix:(ix + size), iy:(iy + size)] = 0
            self.vx[ix:(ix + size), iy:(iy + size)] = 0
            self.vy[ix:(ix + size), iy:(iy + size)] = 0
            self.ux_imp[ix:(ix + size), iy:(iy + size)] = 0
            self.uy_imp[ix:(ix + size), iy:(iy + size)] = 0
        else:
            self.solid[ix:(ix + size), iy:(iy + size)] = False
            self.ux_imp[ix:(ix + size), iy:(iy + size)] = np.nan
            self.uy_imp[ix:(ix + size), iy:(iy + size)] = np.nan
            self.ux[ix:(ix + size), iy:(iy + size)] = 0
            self.uy[ix:(ix + size), iy:(iy + size)] = 0
            self.vx[ix:(ix + size), iy:(iy + size)] = 0
            self.vy[ix:(ix + size), iy:(iy + size)] = 0
            self.sxx_x_old[ix:(ix + size), iy:(iy + size)] = 0
            self.sxy_x_old[ix:(ix + size), iy:(iy + size)] = 0
            self.syy_y_old[ix:(ix + size), iy:(iy + size)] = 0
            self.sxy_y_old[ix:(ix + size), iy:(iy + size)] = 0

        self.is_uimp = np.bitwise_and(np.bitwise_not(np.isnan(self.ux_imp)),
                                      np.bitwise_not(np.isnan(self.uy_imp)))
        self.is_uimp = np.bitwise_and(self.is_uimp, self.solid)

        self.solid_not_uimp = np.float32(np.bitwise_and(np.bitwise_not(self.is_uimp), self.solid))

        self.bx, self.by = self.calc_b()

        return
    def mod_solid_update_solid(self):
        #We need to update solid buffer here in order to see what we draw
        data_masks = np.stack([self.solid, self.solid_not_uimp], axis=-1)
        data_masks = (255 * data_masks).astype('u1') #*255 necessary for correct 8bit data
        self.tex_masks.write(data_masks)

    def mod_solid_buffer_update(self):
        data_pos_vel = np.stack([self.ux, self.uy, self.vx, self.vy], axis=-1).astype('f4')
        self.tex_pos_vel.write(np.ascontiguousarray(data_pos_vel).tobytes())

        data_stress = np.stack([self.sxx_x_old, self.sxy_x_old, self.syy_y_old, self.sxy_y_old], axis=-1).astype('f4')
        self.tex_stress_old.write(np.ascontiguousarray(data_stress).tobytes())
        # Update  External forces (bx, by)
        data_ext = np.stack([self.bx, self.by], axis=-1).astype('f4')
        self.tex_ext.write(np.ascontiguousarray(data_ext).tobytes())

        data_masks = np.stack([self.solid, self.solid_not_uimp], axis=-1)
        data_masks = (255 * data_masks).astype('u1') #*255 necessary for correct 8bit data
        self.tex_masks.write(data_masks)

        return

    # Numpy fields describing the whole state of the solid (the GPU textures are rewritten from them
    # by mod_solid_buffer_update() / mod_solid_update_solid())
    STATE_FIELDS = ('solid', 'ux_imp', 'uy_imp', 'is_uimp', 'solid_not_uimp',
                    'ux', 'uy', 'vx', 'vy',
                    'sxx_x_old', 'syy_x_old', 'sxy_x_old', 'sxx_y_old', 'syy_y_old', 'sxy_y_old',
                    'fx_imp', 'fy_imp', 'px_bound', 'py_bound', 'bx', 'by')

    def get_state(self):
        """Copy of all the fields of the state (displacements, speeds, stresses, solid, imposed
        displacements and forces). Copies, so that the simulation can go on without changing them."""
        return {name: np.array(getattr(self, name), copy=True)
                for name in self.STATE_FIELDS if hasattr(self, name)}

    def set_state(self, state):
        """Put back a state given by get_state(). The GPU textures are not touched: call
        mod_solid_buffer_update() afterwards."""
        for name, value in state.items():
            setattr(self, name, np.array(value, copy=True))

    def reset(self, to_initial=False):
        """Reset the simulation state (displacements, speeds, stresses).
        to_initial=False : the solid and the imposed displacements are erased.
        to_initial=True  : the solid and the imposed displacements are restored to the level
                           given when the solver was created.
        """
        if to_initial:
            self.solid[:] = self.solid_init
            self.ux_imp[:] = self.ux_imp_init
            self.uy_imp[:] = self.uy_imp_init
        else:
            self.solid[:] = False
            self.ux_imp[:] = np.nan
            self.uy_imp[:] = np.nan
        self.ux[:] = 0
        self.uy[:] = 0
        self.vx[:] = 0
        self.vy[:] = 0
        self.sxx_x_old[:] = 0
        self.sxy_x_old[:] = 0
        self.syy_y_old[:] = 0
        self.sxy_y_old[:] = 0

        self.is_uimp = np.bitwise_and(np.bitwise_not(np.isnan(self.ux_imp)),
                                  np.bitwise_not(np.isnan(self.uy_imp)))
        self.is_uimp = np.bitwise_and(self.is_uimp, self.solid)

        self.solid_not_uimp = np.float32(np.bitwise_and(np.bitwise_not(self.is_uimp), self.solid))

        self.bx, self.by = self.calc_b()


        self.mod_solid_update_solid()
        self.mod_solid_buffer_update()

        return


    def update_f_imp(self,fx_imp, fy_imp):
        self.fx_imp = fx_imp.copy()
        self.fy_imp = fy_imp.copy()
        self.bx, self.by = self.calc_b()
        data_ext = np.stack([self.bx, self.by], axis=-1).astype('f4')
        self.tex_ext.write(np.ascontiguousarray(data_ext).tobytes())
        return

    def def_precond(self):

        nx = self.precond_n
        ny = self.precond_n
        x = np.arange(nx) - np.floor((nx - 1) / 2)
        y = np.arange(ny) - np.floor((ny - 1) / 2)
        gridy, gridx = np.meshgrid(y, x)
        r = (1+np.sqrt(gridx ** 2 + gridy ** 2))

        if self.precond_type == 'formula':
            precond = 1 / (r**2)
            # precond = np.exp((1-r))
            precond_xx = precond
            precond_xy = precond * gridx * gridy / ( 1 + np.sqrt(gridx**2 * gridy**2))
            precond_yy = precond
            precond_yx = precond_xy.transpose()
        elif self.precond_type == 'robust':
            precond = 1 / (r**2)
            # precond = np.exp((1-r))
            precond_xx = precond
            precond_xy = precond * 0
            precond_yy = precond
            precond_yx = precond_xy.transpose()
        elif self.precond_type == 'linear':
            precond = 1 - (r - 1) / np.floor((nx - 1) / 2)
            precond[precond<0] = 0
            # precond = np.exp((1-r))
            precond_xx = precond
            precond_xy = precond * 0
            precond_yy = precond
            precond_yx = precond_xy.transpose()
        elif self.precond_type == 'compute':
            if self.precond_n >= 7:
                #Compute a preconditioning matrix using the results for a square with 0 displacement on edges,
                #And unit displacement in the center
                solid = np.ones([nx, ny], dtype=bool)
                ux_imp = np.zeros(solid.shape)
                ux_imp[1:-1, 1:-1] = np.nan
                uy_imp = ux_imp.copy()
                ux_imp[r == 1] = 1
                uy_imp[r == 1] = 0


                test = ElasticProblem(solid, self.elas_lambda, self.elas_mu, self.lm, ux_imp, uy_imp,
                                      max_res = self.max_res, precond_type = 'formula')
                n_iter, resx, resy, res_max_convergence, convergence_hist = test.cg_loop()
                precond_xx = test.ux
                precond_xy = test.uy
                precond_yy = test.ux.transpose()
                precond_yx = test.uy.transpose()
            else:
                error('precond_n must be >= 7 for ''compute'' option')
        elif self.precond_type == 'none':
            precond = np.ones([1,1])
            # precond = np.exp((1-r))
            precond_xx = precond
            precond_xy = precond * 0
            precond_yy = precond
            precond_yx = precond * 0
        else:
            error(str(self.precond_type) + 'not a valid precond type')

        return precond_xx, precond_xy, precond_yy, precond_yx

    def cg_loop(self):
        """
        :return: ux, uy : Displacements solutions
        :return: n_iter : number of iterations
        :return: resx,resy : residual

        Solve a_u = b
        """
        n_iter = 0
        res_max_convergence = 1e9
        convergence_hist=[]

        #Displacement BC

        self.ux[self.is_uimp] =\
            self.ux_imp[self.is_uimp]
        self.uy[self.is_uimp] = \
            self.uy_imp[self.is_uimp]

        # Calculate initial residual and search direction
        bx, by = self.calc_b()
        a_u_x,a_u_y = self.calc_a_u(self.ux,self.uy)
        resx = bx-a_u_x
        resy = by-a_u_y
        dx = resx
        dy = resy
        if self.precond:
            # preconditioning d
            pdx = conv_big(dx, self.precond_xx) + conv_big(dy, self.precond_yx)
            pdy = conv_big(dy, self.precond_yy) + conv_big(dx, self.precond_xy)
            pdx[np.bitwise_or(self.is_uimp,np.bitwise_not(self.solid))] = 0
            pdy[np.bitwise_or(self.is_uimp,np.bitwise_not(self.solid))] = 0

        else:
            pdx=dx
            pdy=dy

        # Convvergence loop
        while n_iter <= self.max_iter and res_max_convergence > self.max_res:
            #update variables
            n_iter=n_iter+1

            #Calculate new displacement field
            a_d_x,a_d_y = self.calc_a_u(pdx,pdy)
            d_a_d = np.dot(dx.ravel(),a_d_x.ravel()) + np.dot(dy.ravel(),a_d_y.ravel())
            alpha = (np.dot(resx.ravel(),dx.ravel()) + np.dot(resy.ravel(),dy.ravel())) / d_a_d

            self.ux = self.ux + alpha * pdx
            self.uy = self.uy + alpha * pdy

            #Calculate new residual
            resx = resx - alpha * a_d_x
            resy = resy - alpha * a_d_y

            #Check convergence
            res_max_convergence = np.max(
                [np.max(np.abs(resx.ravel())),
                 np.max(np.abs(resy.ravel()))])
            convergence_hist.append(res_max_convergence)

            #Calculate new search direction
            beta = -((np.dot(resx.ravel(),a_d_x.ravel())
                     + np.dot(resy.ravel(),a_d_y.ravel()))
                    / d_a_d)
            dx = resx + beta*dx
            dy = resy + beta*dy

            if self.precond:
                #preconditioning
                pdx = conv_big(dx, self.precond_xx) + conv_big(dy, self.precond_yx)
                pdy = conv_big(dy, self.precond_yy) + conv_big(dx, self.precond_xy)

                # Pas besoin de mettre ces lignes la a chaque itéaration car avec isddx/y ces points
                # ne sont pas pris en compte dans le calcul de sigma. Mais évite des additions alors...
                pdx[np.bitwise_or(self.is_uimp,np.bitwise_not(self.solid))] = 0
                pdy[np.bitwise_or(self.is_uimp,np.bitwise_not(self.solid))] = 0

            else:
                pdx = dx
                pdy = dy

        return n_iter,resx,resy,res_max_convergence,convergence_hist

    def calc_a_u(self,uxt,uyt):
        #In the bulk, a_u = div(sigma)
        #On the frontier, div(sigma) is modified to take into account the boundary condition
        #WHere the displacement is imposed, a_u=0
        #Elsewhere, it is 0
        #uxt,uyt are 2d matrices of displacements

        sxx_x,sxy_x,syy_y,sxy_y = self.calc_stress(uxt,uyt)
        return self.calc_a_u_sig(sxx_x,sxy_x,syy_y,sxy_y)

    # @profile
    def calc_a_u_sig(self,sxx_x,sxy_x,syy_y,sxy_y ):
        # We could remove this /lm division by multiplying b by lm
        a_u_x = (conv(sxx_x,self.ddxx / self.lm)
                 + conv(sxy_y,self.ddyy / self.lm))
        a_u_y = (conv(syy_y, self.ddyy / self.lm)
                 + conv(sxy_x, self.ddxx) / self.lm)

        a_u_x *= self.solid_not_uimp
        a_u_y *= self.solid_not_uimp

        return a_u_x,a_u_y

    def calc_b(self):
        #In the bulk, b= fx_imp, fy_imp (volumic forces, no inertia taken into account at this stage)
        #On the frontier, b = px_bound/lm,py_bound/lm
        # /lm so that the units are the same everywhere
        # Where displacement is imposed, b=0
        #Elsewhere, b=0

        bx = -self.fx_imp * self.solid
        by = -self.fy_imp * self.solid
        bx[self.frontier] -= self.px_bound[self.frontier] / self.lm
        by[self.frontier] -= self.py_bound[self.frontier] / self.lm

        bx[np.bitwise_not(np.isnan(self.ux_imp))] = 0
        by[np.bitwise_not(np.isnan(self.uy_imp))] = 0

        return bx,by

    # @profile
    def calc_stress(self,uxt,uyt):
        # Calculate the stress in the center of the mesh edges

        # First, unpack self.xxx variables into local variables
        isddx1 = self.isddx1
        isddx2 = self.isddx2
        isddy1 = self.isddy1
        isddy2 = self.isddy2

        meanx_4 = self.meanx_4
        meany_4 = self.meany_4

        # First, calculate def at mesh cell centers
        duxdx2 = conv22(uxt, self.ddx2_2lm)
        duxdx2 *= isddx2
        duxdy2 = conv22(uxt, self.ddy2_4lm)
        duxdy2 *= isddy2
        duydx2 = conv22(uyt, self.ddx2_4lm)
        duydx2 *= isddx2
        duydy2 = conv22(uyt, self.ddy2_2lm)
        duydy2 *= isddy2

        exx = conv22(uxt, self.ddx1_2lm)
        exx *= isddx1
        exx += duxdx2
        eyy = conv22(uyt, self.ddy1_2lm)
        eyy *= isddy1
        eyy += duydy2
        exy = conv22(uxt, self.ddy1_4lm)
        exy *= isddy1
        exy += duxdy2
        eyx = conv22(uyt, self.ddx1_4lm)
        eyx *= isddx1
        eyx += duydx2

        # multiply by two on frontiers to compensate where isddx/isddy = 0
        exx[self.y_frontier_def] *= 2
        eyy[self.x_frontier_def] *= 2
        exy[self.x_frontier_def] *= 2
        eyx[self.y_frontier_def] *= 2

        # frontier correction to be coherent with sigma.normal = 0
        exx[self.x_frontier_def_s] = self.coef * eyy[self.x_frontier_def_s]
        eyy[self.y_frontier_def_s] = self.coef * exx[self.y_frontier_def_s]
        exy[self.y_frontier_def_s] = -eyx[self.y_frontier_def_s]
        eyx[self.x_frontier_def_s] = -exy[self.x_frontier_def_s]

        # Average + mod to have def on edges _x perpendicular to x, and _y perpendicular to y
        # Multiplied by the right factors to calculate stress directly
        exx_x = conv22(exx + (2 * self.elas_lambda_ratio) * eyy, meany_4) # merging ex and ayy for stress computation
        exx_x += duxdx2
        exy_x = conv22(2 * exy + eyx, meany_4)#exy + eyx
        exy_x += duydx2

        # duydx2 /2 necessary for exy/eyx because of epsilonxy definition
        eyy_y = conv22(eyy + (2 * self.elas_lambda_ratio) * exx, meanx_4)
        eyy_y += duydy2
        exy_y = conv22(exy + 2 * eyx , meanx_4) # exy + eyx
        exy_y += duxdy2

        ### Now calculate stress from def #######

        # Calculate stress from def

        # Frontier adjustments + multiplication by elastic constants
        # sxx stress is zero on x frontier, same for syy on y frontier
        exx_x *= self.isstress_x_edge_lambda_2mu
        eyy_y *= self.isstress_y_edge_lambda_2mu
        exy_x *= self.isstress_x_edge_2mu
        exy_y *= self.isstress_y_edge_2mu

        return exx_x,exy_x,eyy_y,exy_y
    def nfi_calc_stress(self, ux, uy):
        sxx_x, sxy_x, syy_y, sxy_y = nfi_calc_stress(
            ux,
            uy,
            self.sxx_x_old, self.sxy_x_old, self.syy_y_old, self.sxy_y_old,
            self.lm,
            self.isddx1b,
            self.isddx2b,
            self.isddy1b,
            self.isddy2b,
            self.coef,
            self.elas_lambda_ratio,
            self.y_frontier_defb,
            self.x_frontier_defb,
            self.x_frontier_def_sb,
            self.y_frontier_def_sb,
            self.isstress_x_edge_lambda_2mu,
            self.isstress_y_edge_lambda_2mu,
            self.isstress_x_edge_2mu,
            self.isstress_y_edge_2mu,
            (1 - np.exp(-self.explicit_a * self.dt)) / self.explicit_a,  # visco_fact_1,
            np.exp(-self.explicit_a * self.dt)
        )
        return sxx_x, sxy_x, syy_y, sxy_y

    # @profile
    def calc_stress_explicit(self):
        #######
        # Calculating stress for a Standard Linear Solid (Zener)
        # Viscoelastic parameters G0/G1/Eta1 normalized so that the long term response
        # is the same as the elastic response

        #NUmpy+OpenCV version
        sxx_x,sxy_x,syy_y,sxy_y = self.calc_stress(
            self.explicit_b * self.ux + self.G0 * self.vx,
            self.explicit_b * self.uy + self.G0 * self.vy)

        temp = (1 - np.exp(-self.explicit_a * self.dt)) / self.explicit_a
        sxx_x *= temp
        sxy_x *= temp
        syy_y *= temp
        sxy_y *= temp

        temp = np.exp(-self.explicit_a * self.dt)
        sxx_x += self.sxx_x_old * temp
        sxy_x += self.sxy_x_old * temp
        syy_y += self.syy_y_old * temp
        sxy_y += self.sxy_y_old * temp

        self.sxx_x_old[:] = sxx_x
        self.sxy_x_old[:] = sxy_x
        self.syy_y_old[:] = syy_y
        self.sxy_y_old[:] = sxy_y

        return sxx_x,sxy_x,syy_y,sxy_y

    # @profile
    def explicit_step_numpy(self):
        #Explicit step using LeapFrog method
        sxx_x, sxy_x, syy_y, sxy_y = self.calc_stress_explicit()
        a_u_x, a_u_y = self.calc_a_u_sig(sxx_x, sxy_x, syy_y, sxy_y )

        acc_x = ( a_u_x - self.bx - self.damping_eff * self.vx) #division by vol_mass on next line for speed
        acc_y = ( a_u_y - self.by + self.damping_eff * self.vy)

        dvx = acc_x * ( self.dt/ self.vol_mass )
        dvy = acc_y * ( self.dt/ self.vol_mass )

        self.vx += dvx
        self.vy += dvy


        self.ux += self.vx * self.dt
        self.uy += self.vy * self.dt

    def explicit_step_numba(self):
        (self.ux, self.uy, self.vx, self.vy,
         self.sxx_x_old, self.sxy_x_old, self.syy_y_old,
         self.sxy_y_old) = explicit_step(
            self.ux,
            self.uy,
            self.vx,
            self.vy,
            self.sxx_x_old, self.sxy_x_old, self.syy_y_old, self.sxy_y_old,
            self.lm,
            self.isddx1b,
            self.isddx2b,
            self.isddy1b,
            self.isddy2b,
            self.coef,
            self.elas_lambda_ratio,
            self.y_frontier_defb,
            self.x_frontier_defb,
            self.x_frontier_def_sb,
            self.y_frontier_def_sb,
            self.isstress_x_edge_lambda_2mu,
            self.isstress_y_edge_lambda_2mu,
            self.isstress_x_edge_2mu,
            self.isstress_y_edge_2mu,
            self.solid_not_uimp,
            self.explicit_b,
            self.G0,
            (1 - np.exp(-self.explicit_a * self.dt)) / self.explicit_a, #visco_fact_1,
            np.exp(-self.explicit_a * self.dt), #viscu_fact2
            self.bx, self.by,
            self.dt / self.vol_mass,
            self.damping_eff, self.dt
        )

    def explicit_step(self):
        self.calc_stress_gpu.run(self.gx, self.gy)
        self.ctx.memory_barrier(moderngl.SHADER_IMAGE_ACCESS_BARRIER_BIT)
        self.update_pos_gpu.run(self.gx, self.gy)
        self.ctx.memory_barrier(moderngl.SHADER_IMAGE_ACCESS_BARRIER_BIT)


    def get_results(self):
        self.ctx.finish()

        # Pos_Vel ( ux, uy, vx, vy)
        data_pv = self.tex_pos_vel.read()
        res_pv = np.frombuffer(data_pv, dtype='f4').reshape(self.solid.shape[0], self.solid.shape[1], 4)

        self.ux = res_pv[:, :, 0].copy()  # Canal R
        self.uy = res_pv[:, :, 1].copy()  # Canal G
        self.vx = res_pv[:, :, 2].copy()  # Canal B
        self.vy = res_pv[:, :, 3].copy()  # Canal A

        # Stress ( sxx, sxy_x, syy, sxy_y)
        data_s = self.tex_stress_old.read()
        res_s = np.frombuffer(data_s, dtype='f4').reshape(self.solid.shape[0], self.solid.shape[1], 4)

        self.sxx_x_old = res_s[:, :, 0].copy()
        self.sxy_x_old = res_s[:, :, 1].copy()
        self.syy_y_old = res_s[:, :, 2].copy()
        self.sxy_y_old = res_s[:, :, 3].copy()

        # Solid and solid not uimp
        data_sol = self.tex_masks.read()
        res_sol = np.frombuffer(data_sol, dtype=np.uint8).reshape(self.solid.shape[0], self.solid.shape[1], 2)

        self.solid = res_sol[:, :, 0] > 0
        self.solid_not_uimp = res_sol[:, :, 1] > 0

        return

    def calc_VM_stress(self):
        # Calculate the second invariant of the deviatoric stress tensor
        # and deduce the "Von Mises Stress" for Von mises yield stress criterion
        # For post processing only

        # Average edge stress on cell centre
        sxx = conv(self.sxx_x_old, np.abs(self.ddxx) / 2)
        syy = conv(self.syy_y_old, np.abs(self.ddyy) / 2)
        sxy = (conv(self.sxy_x_old, np.abs(self.ddxx) / 4) +
                   conv(self.sxy_y_old, np.abs(self.ddyy) / 4))
        sxx *= self.solid_not_uimp
        syy *= self.solid_not_uimp
        sxy *= self.solid_not_uimp

        # Calculate szz (plane def) and pressure
        nu = self.elas_lambda / 2 / (self.elas_lambda + self.elas_mu)
        szz = nu * (sxx + syy)
        p = 1/3 * (sxx + syy + szz)
        #
        # Deviatoric stress tensor
        sxx -= p
        syy -= p
        szz -= p

        # Deduce J2 invariant
        J2 = 1/2 * (sxx**2 + syy**2 + szz**2) + sxy**2

        return np.sqrt(3*J2)