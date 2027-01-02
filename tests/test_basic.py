##############################################################################
#
# Copyright (c) 2016, Mandar Chitre
#
# This file is part of arlpy which is released under Simplified BSD License.
# See file LICENSE or go to http://www.opensource.org/licenses/BSD-3-Clause
# for full license details.
#
##############################################################################

import unittest
from unittest import mock
import base64
import contextlib
import io
import os
import shutil
import stat
import struct
import tempfile
import warnings
import numpy as np
import pandas as pd
import scipy.signal as sp
import matplotlib.pyplot as pyplot
import bokeh.models

from .context import utils, geo, uwa, uwapm, signal, comms, bf, stable, plot, dtla, hidaq, romanis, unet

datadir = os.path.join(os.path.dirname(__file__), 'data')

def shown_figures(show):
    return [c[0][0] for c in show.call_args_list]

class MyTestCase(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)
        w = warnings.catch_warnings()
        w.__enter__()
        self.addCleanup(w.__exit__, None, None, None)
        warnings.simplefilter('error', DeprecationWarning)
        self.addCleanup(pyplot.close, 'all')

    def assertApproxEqual(self, x, y, precision=0):
        self.assertEqual(np.round(x, decimals=precision), np.round(y, decimals=precision))

    def assertArrayEqual(self, a, b, msg='', precision=None):
        if precision is None:
            np.testing.assert_array_equal(a, b, err_msg=msg)
        else:
            np.testing.assert_almost_equal(a, b, decimal=precision, err_msg=msg)

class UtilsTestSuite(MyTestCase):

    def test_dB_conversions(self):
        self.assertEqual(utils.mag2db(10.0), 20.0)
        self.assertEqual(utils.db2mag(20.0), 10.0)
        self.assertEqual(utils.pow2db(100.0), 20.0)
        self.assertEqual(utils.db2pow(20.0), 100.0)

    def test_linspace(self):
        x = utils.linspace2d(0, 1, 2, 0, 1, 3)
        self.assertArrayEqual(x, [[0, 0], [0, 0.5], [0, 1], [1, 0], [1, 0.5], [1, 1]])
        x = utils.linspace3d(0, 1, 2, 0, 1, 3, 0, 0, 1)
        self.assertArrayEqual(x, [[0, 0, 0], [0, 0.5, 0], [0, 1, 0], [1, 0, 0], [1, 0.5, 0], [1, 1, 0]])

    def test_rotation_matrix(self):
        x = utils.rotation_matrix(0, 0, 0)
        self.assertArrayEqual(x, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], precision=6)
        x = utils.rotation_matrix(np.pi/2, 0, 0)
        self.assertArrayEqual(x, [[1, 0, 0], [0, 0, -1], [0, 1, 0]], precision=6)
        x = utils.rotation_matrix(np.pi, 0, 0)
        self.assertArrayEqual(x, [[1, 0, 0], [0, -1, 0], [0, 0, -1]], precision=6)
        x = utils.rotation_matrix(0, np.pi/2, 0)
        self.assertArrayEqual(x, [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], precision=6)
        x = utils.rotation_matrix(0, np.pi, 0)
        self.assertArrayEqual(x, [[-1, 0, 0], [0, 1, 0], [0, 0, -1]], precision=6)
        x = utils.rotation_matrix(0, 0, np.pi/2)
        self.assertArrayEqual(x, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], precision=6)
        x = utils.rotation_matrix(0, 0, np.pi)
        self.assertArrayEqual(x, [[-1, 0, 0], [0, -1, 0], [0, 0, 1]], precision=6)

    def test_broadcastable_to(self):
        x = np.array([1,2,3])
        y = utils.broadcastable_to(x, (2,3,4), 1)
        self.assertArrayEqual(y, [[1],[2],[3]])
        y = utils.broadcastable_to(x, (3,2,4), 0)
        self.assertArrayEqual(y, [[[1]],[[2]],[[3]]])
        y = utils.broadcastable_to(x, (2,4,3), 2)
        self.assertArrayEqual(y, [1,2,3])
        y = utils.broadcastable_to(x, (2,4,3), -1)
        self.assertArrayEqual(y, [1,2,3])
        y = utils.broadcastable_to(x, (2,4,3))
        self.assertArrayEqual(y, [1,2,3])
        y = utils.broadcastable_to(x, (2,3,4))
        self.assertArrayEqual(y, [[1],[2],[3]])

    def test_progress(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            steps = list(utils.progress(20, width=10))
        self.assertEqual(steps, list(range(20)))
        self.assertEqual(out.getvalue(), '-'*10 + '|\n' + '>'*10 + '\n')

class GeoTestSuite(MyTestCase):

    def test_south_west(self):
        x = (-33.75, -70.5, 10.0)
        self.assertEqual(geo.dm(x), (-33.0, 45.0, -70.0, 30.0))
        self.assertEqual(geo.d(geo.dm(x)), (-33.75, -70.5))
        self.assertEqual(geo.d(geo.dms(x)), (-33.75, -70.5))
        self.assertEqual(geo.dz(geo.dmz(x)), x)
        self.assertEqual(geo.dz(geo.dmsz(x)), x)
        self.assertEqual(geo.d((-33, 45, -70, 30)), (-33.75, -70.5))
        self.assertEqual(geo.d((-33, 45, 36, -70, 30, 18)), (-33.76, -70.505))
        # less than a degree away from the equator and the prime meridian
        y = (-0.5, -0.25)
        self.assertEqual(geo.d(geo.dm(y)), y)
        self.assertEqual(geo.d(geo.dms(y)), y)
        self.assertEqual(geo.str(geo.dm(y)), geo.str((-0.0, 30.0, -0.0, 15.0)))
        self.assertTrue(geo.str(geo.dm(y)).endswith("'W"))
        self.assertIn("'S", geo.str(geo.dm(y)))
        # zero degrees takes its sign from the minutes, or from the seconds
        self.assertEqual(geo.d((0, -30, 0, -15)), y)
        self.assertEqual(geo.d((0, -30, 0, 15)), (-0.5, 0.25))
        self.assertEqual(geo.dz((0, -30, 0, -15, 5)), (-0.5, -0.25, 5.0))
        self.assertEqual(geo.d((0, -30, -36, 0, -15, -18)), (-0.51, -0.255))
        self.assertEqual(geo.d((0, 0, -36, 0, 0, -18)), (-0.01, -0.005))
        self.assertEqual(geo.d((0, 30, 0, 15)), (0.5, 0.25))
        self.assertEqual(geo.d((-0.0, 30, -0.0, 15)), y)

    def test_str_south_west(self):
        self.assertEqual(geo.str((0, -30, 0, -15)), u"0\N{DEGREE SIGN}30.0000'S, 0\N{DEGREE SIGN}15.0000'W")
        self.assertEqual(geo.str((0, -30, 0, 15, 5)), u"0\N{DEGREE SIGN}30.0000'S, 0\N{DEGREE SIGN}15.0000'E, 5.000m")
        self.assertEqual(geo.str((0, -30, -36, 0, -15, -18)), u"0\N{DEGREE SIGN}30'36.00\"S, 0\N{DEGREE SIGN}15'18.00\"W")
        self.assertEqual(geo.str((0, 0, -36, 0, 0, 18, 5)), u"0\N{DEGREE SIGN}0'36.00\"S, 0\N{DEGREE SIGN}0'18.00\"E, 5.000m")
        self.assertEqual(geo.str((-33, 45, -70, 30)), u"33\N{DEGREE SIGN}45.0000'S, 70\N{DEGREE SIGN}30.0000'W")
        self.assertEqual(geo.str((-33.75, 70.5)), u"33.750000\N{DEGREE SIGN}S, 70.500000\N{DEGREE SIGN}E")
        self.assertEqual(geo.str((1, 18, 103, 48)), u"1\N{DEGREE SIGN}18.0000'N, 103\N{DEGREE SIGN}48.0000'E")
        with self.assertRaises(ValueError):
            geo.str((1,))

    def test_pos(self):
        self.assertEqual(list(map(round, geo.pos([1, 103, 20]))), [277438, 110598, 20])
        self.assertEqual(geo.zone([1, 103]), (48, 'N'))
        self.assertEqual(geo.zone([1, 103, 20]), (48, 'N'))
        x = (1.25, 103.5, 10.0)
        y = geo.latlong(geo.pos(x), geo.zone(x))
        self.assertEqual(tuple(np.round(y, 5)), x)
        self.assertEqual(geo.d(x), (1.25, 103.5))
        self.assertEqual(geo.dm(x), (1.0, 15.0, 103.0, 30.0))
        self.assertEqual(geo.dms(x), (1.0, 15.0, 0.0, 103.0, 30.0, 0))
        self.assertEqual(geo.dz(x), (1.25, 103.5, 10.0))
        self.assertEqual(geo.dmz(x), (1.0, 15.0, 103.0, 30.0, 10.0))
        self.assertEqual(geo.dmsz(x), (1.0, 15.0, 0.0, 103.0, 30.0, 0.0, 10.0))
        p1 = [100.0, 200.0, -5.0]
        p2 = [400.0, 600.0, -5.0]
        self.assertEqual(geo.distance(p1, p1), 0.0)
        self.assertEqual(geo.distance(p1, p2), 500.0)
        self.assertEqual(list(map(round, geo.pos([1, 103, 20], origin=(1, 103)))), [0, 0, 20])
        org = (1, 103)
        y = geo.latlong(geo.pos(x, origin=org), origin=org)
        self.assertEqual(tuple(np.round(y, 5)), x)

    def test_origin_across_zone_border(self):
        for org, x in [((54, 5.995), (54.001, 6.005)),
                       ((54, 6.005), (54.001, 5.995)),
                       ((-0.001, 103.9), (0.002, 103.901)),
                       ((0.001, 103.9), (-0.002, 103.901)),
                       ((-17, 179.999), (-17.001, -179.999)),
                       ((0.001, 102.001), (-0.001, 101.999))]:
            p = geo.pos(x, origin=org)
            dlon = (x[1]-org[1]+180) % 360 - 180
            self.assertAlmostEqual(p[0], dlon*111320*np.cos(np.radians(org[0])), delta=10)
            self.assertAlmostEqual(p[1], (x[0]-org[0])*111000, delta=30)
            y = geo.latlong(p, origin=org)
            self.assertAlmostEqual(y[0], x[0], places=6)
            self.assertAlmostEqual((y[1]-x[1]+180) % 360 - 180, 0, places=6)

    def test_latlong_far_from_origin(self):
        for org, x in [((0.5, 5.9), (0.6, 7.9)), ((40, 0.1), (-1, 9.9)), ((-33, 103.9), (-30, 99))]:
            y = geo.latlong(geo.pos(x, origin=org), origin=org)
            self.assertAlmostEqual(y[0], x[0], places=4)
            self.assertAlmostEqual(y[1], x[1], places=4)

    def test_latlong_array(self):
        x, y = np.array([10., 2000.]), np.array([5., -300.])
        for org in [(1.25, 103.9), (0.001, 103.9), (-33, 103.9)]:
            lat, lon, _ = geo.latlong((x, y), origin=org)
            for i in range(2):
                z = geo.latlong((x[i], y[i]), origin=org)
                self.assertAlmostEqual(lat[i], z[0], places=9)
                self.assertAlmostEqual(lon[i], z[1], places=9)

class UwaTestSuite(MyTestCase):

    def test_soundspeed(self):
        self.assertApproxEqual(uwa.soundspeed(27, 35, 10), 1539)

    def test_absorption(self):
        self.assertApproxEqual(utils.mag2db(uwa.absorption(10000, temperature=15)), -1)
        self.assertApproxEqual(utils.mag2db(uwa.absorption(50000)), -11)
        self.assertApproxEqual(utils.mag2db(uwa.absorption(100000)), -36)
        self.assertApproxEqual(utils.mag2db(uwa.absorption(100000, temperature=14, salinity=38.5, depth=0)), -40)
        self.assertApproxEqual(utils.mag2db(uwa.absorption(100000, temperature=14, salinity=38.5, depth=2000)), -30)
        self.assertApproxEqual(utils.mag2db(uwa.absorption(100000, temperature=14, salinity=38.5, depth=6000)), -16)

    def test_absorption_filter(self):
        b = uwa.absorption_filter(200000)
        w, h = sp.freqz(b, 1, 4)
        h = utils.mag2db(np.abs(h))
        self.assertEqual(list(np.round(h)), [0.0, -3.0, -11.0, -22.0])

    def test_absorption_fresh_water(self):
        self.assertEqual(uwa.absorption(0, salinity=0), 1)
        self.assertArrayEqual(uwa.absorption(np.array([0, 100000]), salinity=0), [1, uwa.absorption(100000, salinity=0)])
        b = uwa.absorption_filter(200000, salinity=0)
        w, h = sp.freqz(b, 1, [np.pi/4, np.pi/2])
        self.assertArrayEqual(np.abs(h), uwa.absorption(np.array([25000, 50000]), salinity=0), precision=2)

    def test_density(self):
        self.assertApproxEqual(uwa.density(27, 35), 1023)

    def test_reflection(self):
        self.assertApproxEqual(uwa.reflection_coeff(0, 1200, 1600, 0, 1023, 1540), 0.0986, precision=4)
        self.assertApproxEqual(uwa.reflection_coeff(0.5, 1200.0, 1600.0, 0.2, 1023, 1540), 0.0855-0.1278j, precision=4)

    def test_doppler(self):
        self.assertEqual(uwa.doppler(0, 50000), 50000)
        self.assertApproxEqual(uwa.doppler(10, 50000), 50325)
        self.assertApproxEqual(uwa.doppler(-10, 50000), 49675)

    def test_bubble_resonance(self):
        self.assertApproxEqual(uwa.bubble_resonance(100e-6), 32465.562964469198)
        self.assertApproxEqual(uwa.bubble_resonance(32e-6), 101454.88426396625)
        self.assertApproxEqual(uwa.bubble_resonance(100e-6, depth=10), 45796.45437634176)

    def test_bubble_surface_loss(self):
        self.assertApproxEqual(utils.mag2db(uwa.bubble_surface_loss(15, 20000, 1.396)), -6.5, precision=1)
        self.assertApproxEqual(utils.mag2db(uwa.bubble_surface_loss(10, 20000, 1.396)), -3.4, precision=1)
        self.assertApproxEqual(utils.mag2db(uwa.bubble_surface_loss(5, 20000, 1.396)), -0.5, precision=1)

    def test_bubble_soundspeed(self):
        self.assertApproxEqual(uwa.bubble_soundspeed(0, 1500), 1500)
        self.assertApproxEqual(uwa.bubble_soundspeed(1e-5, 1500), 1372)
        self.assertApproxEqual(uwa.bubble_soundspeed(1, 1500, 330), 330)

    def test_pressure(self):
        nbits = 16
        V_ref = 1.0
        x_volt = V_ref*signal.cw(64, 1, 512)
        x_bit = x_volt*(2**(nbits-1))
        sensitivity = 0
        gain = 0
        p1 = uwa.pressure(x_volt, sensitivity, gain)
        p2 = uwa.pressure(x_bit, sensitivity, gain, volt_params=(nbits, V_ref))
        self.assertArrayEqual(p1, p2)

    def test_spl(self):
        p = signal.cw(64, 1, 512)
        self.assertApproxEqual(uwa.spl(p), 20*np.log10(1/np.sqrt(2)))

class UwapmTestSuite(MyTestCase):

    def test_arrivals_sum_to_coherent_field(self):
        import shutil
        if shutil.which("bellhop.exe") is None:
            self.skipTest("bellhop.exe not on PATH")
        r = np.arange(100.0, 5001.0, 100.0)
        env = uwapm.create_env2d(frequency=1000, depth=50, bottom_soundspeed=1700, bottom_density=1900,
                                 bottom_absorption=0.8, tx_depth=20, rx_depth=30, rx_range=r)
        arr = uwapm.compute_arrivals(env)
        p = np.asarray(uwapm.compute_transmission_loss(env, mode=uwapm.coherent)).ravel()
        s = np.array([arr[arr.rx_range_ndx == j].arrival_amplitude.sum() for j in range(len(r))])
        err = np.abs(20 * np.log10(np.abs(s) / np.abs(p)))
        self.assertLess(np.median(err), 0.5)
        self.assertLess(np.max(err), 2.0)

    def test_no_models(self):
        with mock.patch.dict(os.environ, {"PATH": ""}):
            self.assertEqual(uwapm.models(), [])

    def test_bellhop_not_found(self):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"PATH": ""}), contextlib.redirect_stdout(out):
            arrivals = uwapm.compute_arrivals(uwapm.create_env2d(), model='bellhop')
        self.assertIsNone(arrivals)
        self.assertIn('Unable to run bellhop.exe', out.getvalue())

    @unittest.skipIf(os.name == 'nt', 'needs a POSIX shell')
    def test_bellhop_failure_output(self):
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as d:
            fname = os.path.join(d, 'bellhop.exe')
            with open(fname, 'w') as f:
                f.write('#!/bin/sh\necho cannot start\nexit 3\n')
            os.chmod(fname, stat.S_IRWXU)
            with mock.patch.dict(os.environ, {"PATH": d}), contextlib.redirect_stdout(out):
                arrivals = uwapm.compute_arrivals(uwapm.create_env2d(), model='bellhop')
        self.assertIsNone(arrivals)
        self.assertIn('Bellhop exited with code 3', out.getvalue())
        self.assertIn('[BELLHOP] cannot start', out.getvalue())

    def rich_env(self):
        return uwapm.create_env2d(
            name='profile', frequency=5000, soundspeed=[[0, 1540], [10, 1530], [20, 1532], [25, 1533]],
            depth=[[0, 25], [500, 20], [1500, 22]], surface=[[0, 0], [700, 1], [1500, 0.5]],
            tx_directionality=[[-90, -10], [0, 0], [90, -10]], bottom_soundspeed=1700, bottom_density=1900,
            bottom_absorption=0.8, bottom_roughness=0.1, tx_depth=5, rx_depth=[5, 10, 15], rx_range=[500, 1000],
            nbeams=100, min_angle=-45, max_angle=45)

    def range_dependent_env(self):
        ssp = pd.DataFrame({0: [1540, 1530, 1532, 1533], 100: [1540, 1535, 1530, 1533], 2000: [1530, 1520, 1522, 1525]},
                           index=[0, 10, 20, 30])
        return uwapm.create_env2d(name='rangedep', soundspeed=ssp, soundspeed_interp=uwapm.linear,
                                  depth=[[0, 30], [2000, 30]], depth_interp=uwapm.curvilinear, rx_range=1500)

    def test_create_env2d(self):
        env = uwapm.create_env2d(depth=40, soundspeed=1540)
        self.assertEqual((env['depth'], env['soundspeed'], env['frequency']), (40, 1540, 25000))
        with self.assertRaises(KeyError):
            uwapm.create_env2d(no_such_parameter=1)
        with self.assertRaises(ValueError):
            uwapm.create_env2d(depth=20, tx_depth=30)
        with self.assertRaises(ValueError):
            uwapm.create_env2d(depth=[[0, 20], [500, 20]], rx_range=1000)
        with self.assertRaises(ValueError):
            uwapm.create_env2d(soundspeed=[[0, 1540], [10, 1530]])
        env = uwapm.create_env2d(depth=25, soundspeed=[[0, 1540], [10, 1530], [20, 1532], [40, 1536]], soundspeed_interp=uwapm.linear)
        self.assertArrayEqual(env['soundspeed'], [[0, 1540], [10, 1530], [20, 1532], [25, 1533]])
        env = uwapm.create_env2d(depth=np.array([20.0]), soundspeed=[1520], rx_range=np.array([500.0]), rx_depth=[10], nbeams=np.array([50]))
        self.assertEqual((env['depth'], env['soundspeed'], env['rx_range'], env['rx_depth'], env['nbeams']), (20, 1520, 500, 10, 50))
        for k in ['depth', 'soundspeed', 'rx_range', 'rx_depth', 'nbeams']:
            self.assertIsInstance(env[k], float)

    def test_print_env(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            uwapm.print_env(self.rich_env())
            uwapm.print_env(self.range_dependent_env())
        lines = [s.split(' : ') for s in out.getvalue().splitlines()]
        self.assertIn(['           frequency', '5000'], lines)
        self.assertIn(['                name', 'rangedep'], lines)

    def test_bellhop_env_files(self):
        expected = {'profile': ['.env', '.bty', '.ati', '.sbp'], 'rangedep': ['.env', '.bty', '.ssp']}
        with tempfile.TemporaryDirectory() as d:
            for env in [self.rich_env(), self.range_dependent_env()]:
                uwapm._Bellhop()._create_env_file(env, 'A', os.path.join(d, env['name']))
                for ext in expected[env['name']]:
                    with open(os.path.join(d, env['name']+ext)) as f1, open(os.path.join(datadir, env['name']+ext)) as f2:
                        self.assertEqual(f1.read(), f2.read(), env['name']+ext)
            self.assertEqual(sorted(os.listdir(d)), sorted(n+ext for n in expected for ext in expected[n]))

    def test_bellhop_arrivals_file(self):
        arrivals = uwapm._Bellhop()._load_arrivals(os.path.join(datadir, 'arrivals'))
        self.assertEqual(arrivals.shape, (122, 14))
        self.assertEqual(arrivals.groupby(['rx_depth_ndx', 'rx_range_ndx']).size().to_dict(), {(0, 0): 20, (0, 1): 42, (1, 0): 22, (1, 1): 38})
        self.assertEqual(sorted(set(arrivals.rx_depth)), [5, 10])
        self.assertEqual(sorted(set(arrivals.rx_range)), [500, 1000])
        self.assertEqual(set(arrivals.tx_depth), {5})
        first = arrivals[arrivals.rx_range_ndx == 0].time_of_arrival.min()
        self.assertGreater(first, 500/1540)
        self.assertLess(first, 1.01*500/1530)
        self.assertArrayEqual(np.imag(arrivals.complex_time_of_arrival) <= 0, True)
        self.assertArrayEqual(np.real(arrivals.complex_time_of_arrival), arrivals.time_of_arrival)
        self.assertLess(np.max(np.abs(arrivals.angle_of_departure)), 30)
        ir = uwapm.arrivals_to_impulse_response(arrivals[arrivals.rx_range_ndx == 0], fs=48000)
        self.assertEqual(len(ir), int(np.ceil((arrivals[arrivals.rx_range_ndx == 0].time_of_arrival.max()-arrivals.time_of_arrival.min())*48000))+1)
        self.assertApproxEqual(np.sum(ir), arrivals[arrivals.rx_range_ndx == 0].arrival_amplitude.sum(), precision=12)
        with mock.patch('bokeh.plotting.show') as show:
            uwapm.plot_arrivals(arrivals)
            uwapm.plot_arrivals(arrivals, dB=True)
        self.assertEqual(show.call_count, 2)
        for dB in [False, True]:
            uwapm.pyplot_arrivals(arrivals, dB=dB)
            self.assertEqual(len(pyplot.gca().lines), 122 if dB else 123)
            pyplot.close('all')

    def test_bellhop_rays_file(self):
        rays = uwapm._Bellhop()._load_rays(os.path.join(datadir, 'rays'))
        self.assertEqual(rays.shape, (7, 4))
        self.assertArrayEqual(rays.angle_of_departure, np.linspace(-20, 20, 7), precision=6)
        self.assertEqual(list(rays.surface_bounces), [3, 2, 1, 0, 1, 1, 2])
        self.assertEqual(list(rays.bottom_bounces), [3, 2, 1, 0, 1, 2, 3])
        for ray in rays.ray:
            self.assertArrayEqual(ray[0], [0, 5])
            self.assertGreaterEqual(ray[-1,0], 300)
            self.assertTrue(np.all(ray[:,1] >= 0) and np.all(ray[:,1] <= 20))
        env = uwapm.create_env2d(frequency=5000, depth=20, tx_depth=5, rx_depth=10, rx_range=300)
        with mock.patch('bokeh.plotting.show') as show:
            uwapm.plot_rays(rays)
            uwapm.plot_rays(rays, env=env, invert_colors=True)
        f1, f2 = shown_figures(show)
        self.assertEqual(len(f1.renderers), 7)
        self.assertGreater(len(f2.renderers), 7)
        uwapm.pyplot_rays(rays)
        self.assertEqual(len(pyplot.gca().lines), 7)
        uwapm.pyplot_rays(rays, env=env, invert_colors=True)
        pyplot.close('all')
        with mock.patch('bokeh.plotting.show') as show:
            plot.plot([1, 2, 3])
        self.assertEqual(show.call_count, 1)

    def test_bellhop_shd_file(self):
        tloss = uwapm._Bellhop()._load_shd(os.path.join(datadir, 'tloss'))
        self.assertEqual(tloss.shape, (3, 4))
        self.assertEqual(list(tloss.index), [5, 10, 15])
        self.assertEqual(list(tloss.columns), [250, 500, 750, 1000])
        self.assertArrayEqual(20*np.log10(np.abs(tloss)), [[-57.79, -48.18, -47.85, -46.98], [-40.11, -51.54, -41.51, -54.10], [-53.19, -51.03, -53.40, -50.27]], precision=2)
        env = uwapm.create_env2d(frequency=5000, depth=20, tx_depth=5, rx_depth=[5, 10, 15], rx_range=[250, 500, 750, 1000])
        with mock.patch('bokeh.plotting.show') as show:
            uwapm.plot_transmission_loss(tloss)
            uwapm.plot_transmission_loss(tloss, env=env, clim=[-60, -30])
        f1, f2 = shown_figures(show)
        self.assertArrayEqual(f1.renderers[0].data_source.data['image'][0], 20*np.log10(np.abs(np.flipud(tloss))), precision=6)
        self.assertGreater(len(f2.renderers), 1)
        uwapm.pyplot_transmission_loss(tloss)
        uwapm.pyplot_transmission_loss(tloss, env=env, vmin=-60, vmax=-30)
        pyplot.close('all')

    def test_bellhop_shd_file_with_4_byte_ranges(self):
        with open(os.path.join(datadir, 'tloss.shd'), 'rb') as f:
            data = bytearray(f.read())
        recl, = struct.unpack('i', data[:4])
        for ranges in [[250, 500, 750, 1000], [2, 4, 8, 16], [0, 0.5, 1, 1.5]]:
            data[36*recl:36*recl+32] = struct.pack('4f', *ranges) + bytes(16)
            with tempfile.TemporaryDirectory() as d:
                with open(os.path.join(d, 'tloss.shd'), 'wb') as f:
                    f.write(data)
                tloss = uwapm._Bellhop()._load_shd(os.path.join(d, 'tloss'))
            self.assertEqual(list(tloss.columns), ranges)

    def test_one_element_arrays(self):
        env = uwapm.create_env2d(depth=np.array([20.0]), soundspeed=[1520], tx_depth=[5], rx_depth=np.array([10.0]), rx_range=[500])
        with tempfile.TemporaryDirectory() as d:
            uwapm._Bellhop()._create_env_file(env, 'A', os.path.join(d, 'a'))
            uwapm._Bellhop()._create_env_file(uwapm.create_env2d(depth=20, soundspeed=1520, rx_range=500), 'A', os.path.join(d, 'b'))
            with open(os.path.join(d, 'a.env')) as f1, open(os.path.join(d, 'b.env')) as f2:
                self.assertEqual(f1.read(), f2.read())
        with mock.patch('bokeh.plotting.show') as show:
            uwapm.plot_env(env)
            uwapm.plot_ssp(env)
        self.assertEqual(show.call_count, 2)
        uwapm.pyplot_env(env)
        uwapm.pyplot_ssp(env)

    def test_plot_env(self):
        envs = [uwapm.create_env2d(), self.rich_env(), self.range_dependent_env(),
                uwapm.create_env2d(soundspeed=[[0, 1540], [10, 1530], [20, 1532], [25, 1533]], soundspeed_interp=uwapm.linear, rx_range=20000)]
        with mock.patch('bokeh.plotting.show') as show:
            for env in envs:
                uwapm.plot_env(env)
                uwapm.plot_ssp(env)
        self.assertEqual(show.call_count, 8)
        for env in envs:
            uwapm.pyplot_env(env)
            self.assertGreater(len(pyplot.gca().lines), 2)
            uwapm.pyplot_ssp(env)
            pyplot.close('all')

    def test_arrivals_to_impulse_response(self):
        arrivals = pd.DataFrame({
            'time_of_arrival': [0.1, 0.10001, 0.2],
            'arrival_amplitude': [0.5, 0.25j, -1.0]
        })
        ir = uwapm.arrivals_to_impulse_response(arrivals, fs=1000)
        self.assertEqual(len(ir), 101)
        self.assertEqual(ir[0], 0.5+0.25j)
        self.assertEqual(ir[100], -1.0)
        self.assertEqual(np.count_nonzero(ir), 2)
        ir = uwapm.arrivals_to_impulse_response(arrivals, fs=1000, abs_time=True)
        self.assertEqual(len(ir), 201)
        self.assertEqual(ir[100], 0.5+0.25j)
        self.assertEqual(ir[200], -1.0)

    def test_incoherent_pressure_is_positive(self):
        if shutil.which("bellhop.exe") is None:
            self.skipTest("bellhop.exe not on PATH")
        env = uwapm.create_env2d(rx_range=np.arange(100.0, 1001.0, 100.0))
        p = np.asarray(uwapm.compute_transmission_loss(env, mode=uwapm.incoherent))
        self.assertTrue(np.all(p.real > 0))
        self.assertTrue(np.all(p.imag == 0))

class PlotTestSuite(MyTestCase):

    def test_plot_data_types(self):
        with mock.patch('bokeh.plotting.show') as show:
            plot.plot([1, 2, 3])
            plot.plot(np.arange(5), np.arange(5, dtype=np.float32))
            plot.scatter([1, 2, 3], (4, 5, 6))
            plot.plot([0, 20], [0, 10], hold=True)
            plot.vlines(7, hold=True)
            plot.vlines([12, 15], hold=True)
            plot.hlines(3, hold=True)
            plot.hlines([4, 5])
        self.assertEqual(show.call_count, 4)

    def test_plot_options(self):
        t = np.arange(100)/100
        with mock.patch('bokeh.plotting.show') as show:
            plot.plot(t, np.sin(2*np.pi*t), color='red', style='dashed', marker='o', legend='sine', title='Title',
                      xlabel='Time', ylabel='Value', xlim=[0, 1], ylim=(-2, 2), width=400, height=300)
            plot.plot(np.arange(1, 100), np.arange(1, 100)**2.0, xtype='log', ytype='log', style=None, marker='x')
        f1, f2 = shown_figures(show)
        self.assertEqual(f1.title.text, 'Title')
        self.assertEqual((f1.width, f1.height), (400, 300))
        self.assertEqual((f1.xaxis[0].axis_label, f1.yaxis[0].axis_label), ('Time', 'Value'))
        self.assertEqual((f1.x_range.start, f1.x_range.end, f1.y_range.start, f1.y_range.end), (0, 1, -2, 2))
        self.assertEqual([type(r.glyph).__name__ for r in f1.renderers], ['Line', 'Scatter'])
        self.assertEqual(f1.renderers[0].glyph.line_color, 'red')
        self.assertArrayEqual(f1.renderers[0].data_source.data['y'], np.sin(2*np.pi*t))
        self.assertEqual(f1.legend[0].items[0].label.value, 'sine')
        self.assertIsInstance(f2.xaxis[0], bokeh.models.LogAxis)
        self.assertIsInstance(f2.yaxis[0], bokeh.models.LogAxis)
        self.assertEqual([type(r.glyph).__name__ for r in f2.renderers], ['Scatter'])

    def test_plot_decimation(self):
        x = np.random.normal(size=20000)
        with mock.patch('bokeh.plotting.show') as show:
            plot.plot(x, fs=1000, maxpts=1000)
            for pooling in ['max', 'min', 'mean', 'median']:
                plot.plot(x, fs=1000, maxpts=1000, pooling=pooling)
        figures = shown_figures(show)
        self.assertEqual(len(figures), 5)
        for f in figures:
            data = f.renderers[0].data_source.data
            self.assertEqual(len(data['x']), 1000)
            self.assertEqual(len(data['y']), 1000)
            self.assertApproxEqual(data['x'][-1], 19.98, precision=6)
        self.assertArrayEqual(figures[0].renderers[0].data_source.data['y'], x[::20])
        self.assertArrayEqual(figures[1].renderers[0].data_source.data['y'], np.max(x.reshape((-1, 20)), axis=1))
        self.assertArrayEqual(figures[2].renderers[0].data_source.data['y'], np.min(x.reshape((-1, 20)), axis=1))
        self.assertArrayEqual(figures[3].renderers[0].data_source.data['y'], np.mean(x.reshape((-1, 20)), axis=1))
        self.assertArrayEqual(figures[4].renderers[0].data_source.data['y'], np.median(x.reshape((-1, 20)), axis=1))

    def test_image(self):
        img = np.random.normal(size=(20, 30))
        with mock.patch('bokeh.plotting.show') as show:
            plot.image(img)
            plot.image(img, x=(0, 10), y=(0, 5), clim=(-1, 1), clabel='Level', colormap='Viridis256', title='Image')
        f1, f2 = shown_figures(show)
        self.assertEqual(type(f1.renderers[0].glyph).__name__, 'Image')
        glyph = f2.renderers[0].glyph
        self.assertEqual((glyph.x, glyph.y, glyph.dw, glyph.dh), (0, 0, 10, 5))
        self.assertEqual((glyph.color_mapper.low, glyph.color_mapper.high), (-1, 1))
        self.assertArrayEqual(f2.renderers[0].data_source.data['image'][0], img)
        self.assertEqual(f2.title.text, 'Image')

    def test_annotations(self):
        with mock.patch('bokeh.plotting.show') as show:
            plot.plot([0, 20], [0, 10], hold=True)
            plot.vlines([7, 12], hold=True)
            plot.hlines(3, hold=True)
            plot.text(7, 3, 'demo', color='orange', hold=True)
            plot.box(left=5, right=10, top=8, bottom=2, color='yellow')
        f, = shown_figures(show)
        spans = [a for a in f.center if isinstance(a, bokeh.models.Span)]
        self.assertEqual([(a.location, a.dimension) for a in spans], [(7, 'height'), (12, 'height'), (3, 'width')])
        labels = [a for a in f.center if isinstance(a, bokeh.models.Label)]
        boxes = [a for a in f.center if isinstance(a, bokeh.models.BoxAnnotation)]
        self.assertEqual([(a.x, a.y, a.text) for a in labels], [(7, 3, 'demo')])
        self.assertEqual([(a.left, a.right, a.top, a.bottom) for a in boxes], [(5, 10, 8, 2)])

    def test_spectra(self):
        fs = 1000
        x = signal.cw(100, 2, fs) + 0.1*np.random.normal(size=2000)
        with mock.patch('bokeh.plotting.show') as show:
            plot.specgram(x, fs=fs, nfft=128, noverlap=64)
            plot.psd(x, fs=fs, nfft=256)
            plot.freqz([1, 1, 1, 1], fs=fs)
        f1, f2, f3 = shown_figures(show)
        img = f1.renderers[0].data_source.data['image'][0]
        self.assertEqual(img.shape[0], 65)
        self.assertEqual(np.argmax(np.mean(img, axis=1)), 13)
        data = f2.renderers[0].data_source.data
        self.assertEqual(len(data['x']), 129)
        self.assertApproxEqual(data['x'][np.argmax(data['y'])], 100, precision=-1)
        self.assertEqual([type(r.glyph).__name__ for r in f3.renderers], ['Line', 'Line'])
        self.assertApproxEqual(f3.renderers[0].data_source.data['y'][0], 20*np.log10(4), precision=6)

    def test_figures(self):
        with mock.patch('bokeh.plotting.show') as show:
            with plot.figure(title='Two lines', width=300):
                plot.plot([1, 2, 3])
                plot.plot([3, 2, 1])
            with plot.many_figures(figsize=(300, 200)):
                plot.plot([1, 2, 3])
                plot.plot([3, 2, 1])
                plot.next_row()
                plot.plot([1, 3, 2])
        f, grid = shown_figures(show)
        self.assertEqual(f.title.text, 'Two lines')
        self.assertEqual(len(f.renderers), 2)
        self.assertNotEqual(f.renderers[0].glyph.line_color, f.renderers[1].glyph.line_color)
        self.assertEqual(sorted((row, col) for _, row, col in grid.children), [(0, 0), (0, 1), (1, 0)])
        self.assertEqual({(g.width, g.height) for g, _, _ in grid.children}, {(300, 200)})

    def test_settings(self):
        colors = plot._colors
        self.addCleanup(plot.set_colors, colors)
        self.addCleanup(plot.figsize, *plot._figsize)
        self.addCleanup(plot.theme, 'light')
        plot.set_colors(['red', 'blue'])
        self.assertEqual([plot.color(n) for n in range(3)], ['red', 'blue', 'red'])
        plot.figsize(500, 250)
        plot.theme('dark')
        with mock.patch('bokeh.plotting.show') as show:
            plot.plot([1, 2, 3])
        f, = shown_figures(show)
        self.assertEqual((f.width, f.height), (500, 250))

    def test_markers(self):
        with mock.patch('bokeh.plotting.show') as show, warnings.catch_warnings():
            warnings.simplefilter('error')
            for marker in ['.', 'o', 's', '*', 'x', '+', 'd', '^']:
                plot.scatter([1, 2, 3], [4, 5, 6], marker=marker)
                plot.plot([1, 2, 3], marker=marker, filled=True)
        self.assertEqual(show.call_count, 16)

    def test_iqplot(self):
        with mock.patch('bokeh.plotting.show') as show:
            plot.iqplot(comms.psk(8))
            plot.iqplot(comms.psk(4), labels=['00', '01', '11', '10'])
            plot.iqplot(comms.psk(4), labels=True, size='10pt')
        self.assertEqual(show.call_count, 3)

class DataFileTestSuite(MyTestCase):

    def test_dtla(self):
        frames = np.zeros((100, 26), dtype=np.uint16)
        frames[:,:2] = 0xc0de
        frames[:,2:] = np.arange(24)*2048
        with tempfile.TemporaryDirectory() as d:
            fname = os.path.join(d, 'dtla.dat')
            frames.tofile(fname)
            self.assertTrue(dtla.check(fname))
            self.assertEqual(dtla.get_data_length(fname), 100)
            x = dtla.get_data(fname, detrend=None)
            self.assertEqual(x.shape, (100, 24))
            self.assertArrayEqual(x[0], 5*np.arange(24)/32-2.5)
            self.assertArrayEqual(dtla.get_data(fname, channel=3, start=10, length=20, detrend=None), (5*3/32-2.5)*np.ones(20))
            frames[:,1] = 0
            frames.tofile(fname)
            self.assertFalse(dtla.check(fname))

    def test_hidaq(self):
        samples = np.arange(200).reshape((50, 4))
        with tempfile.TemporaryDirectory() as d:
            fname = os.path.join(d, 'hidaq.dat')
            with open(fname, 'wb') as f:
                f.write(struct.pack('>i', 264))
                f.write(bytes(260))
                f.write(samples.astype('>i2').tobytes())
            self.assertTrue(hidaq.check(fname))
            self.assertEqual(hidaq.get_data_length(fname), 50)
            self.assertArrayEqual(hidaq.get_data(fname), samples/2048)
            self.assertArrayEqual(hidaq.get_data(fname, channel=[1], start=5, length=10), samples[5:15,1]/2048)

    def test_romanis(self):
        frames = 30
        with tempfile.TemporaryDirectory() as d:
            for j in range(8):
                x = np.zeros((frames, 66), dtype=np.int16)
                x[:,2:] = 64*j + np.arange(64) + 1000*np.arange(frames)[:,np.newaxis]
                x.tofile(os.path.join(d, 'DAQ_%d'%(j+1)))
            self.assertApproxEqual(romanis.get_data_length(d), frames/196000)
            x = romanis.get_data(d)
            self.assertEqual(x.shape, (frames, 508))
            self.assertArrayEqual(x[0], np.arange(508))
            self.assertArrayEqual(x[:,70], 70 + 1000*np.arange(frames))
            x = romanis.get_data(d, start=5/196000, length=10/196000)
            self.assertArrayEqual(x[:,70], 70 + 1000*np.arange(5, 15))
            x = romanis.get_data(d, length=20/196000, sensor=70)
            self.assertArrayEqual(x, 70 + 1000*np.arange(20)[:,np.newaxis])

    def test_hidaq_large_file(self):
        with tempfile.TemporaryDirectory() as d:
            fname = os.path.join(d, 'hidaq.dat')
            with open(fname, 'wb') as f:
                f.write(struct.pack('>i', 264))
            with mock.patch('os.stat', return_value=mock.Mock(st_size=264+8*400000000)):
                self.assertEqual(hidaq.get_data_length(fname), 400000000)

    def test_unet(self):
        def encode(x):
            return base64.standard_b64encode(struct.pack('>%df'%(len(x)), *x)).decode()
        with tempfile.TemporaryDirectory() as d:
            fname = os.path.join(d, 'signals.txt')
            with open(fname, 'w') as f:
                f.write('1000|RxBasebandSignalNtf:INFORM rxTime:5000 rssi:-40.5 adc:1 channels:2 fc:12000 fs:24000 (2 baseband samples)\n')
                f.write(encode(range(8))+'\n')
                f.write('1500|some other log entry\n')
                f.write('2000|RxBasebandSignalNtf:INFORM rxTime:6000 adc:2 channels:1 fc:0 fs:96000 (8 samples)\n')
                f.write(encode(range(8, 16))+'\n')
            s = unet.get_signals(fname)
            self.assertEqual(list(s.time), [1000, 2000])
            self.assertEqual(list(s.rxtime), [5000, 6000])
            self.assertEqual(list(s.channels), [2, 1])
            self.assertEqual(list(s.fc), [12000, 0])
            self.assertEqual(list(s.fs), [24000, 96000])
            self.assertEqual(list(s.baseband), [True, False])
            self.assertEqual(list(s.len), [2, 8])
            self.assertEqual(s.rssi[0], -40.5)
            self.assertTrue(np.isnan(s.rssi[1]))
            self.assertArrayEqual(unet.get_signal(s, 0), [[0+1j, 4+5j], [2+3j, 6+7j]])
            self.assertArrayEqual(unet.get_signal(s, 0, order='C'), [[0+1j, 2+3j], [4+5j, 6+7j]])
            self.assertArrayEqual(unet.get_signal(s, 1), np.arange(8, 16))
            self.assertArrayEqual(unet.get_signal(s, s.rxtime == 6000), np.arange(8, 16))
            self.assertIsNone(unet.get_signal(s, s.rxtime == 7000))
            signals = []
            unet.read_signals(fname, lambda hdr, x: signals.append((hdr['rxtime'], hdr['fs'], x.shape)))
            self.assertEqual(signals, [(5000, 24000, (2, 2)), (6000, 96000, (8,))])
            signals = []
            unet.read_signals(fname, lambda hdr, x: signals.append(hdr['rxtime']), lambda hdr: hdr['fc'] == 0)
            self.assertEqual(signals, [6000])
            with open(fname, 'w') as f:
                f.write('1000|RxBasebandSignalNtf:INFORM[adc:1 rxTime:5000 rssi:-85.6 fc:12000.0 fs:24000.5 (2 baseband samples)]\n')
                f.write(encode(range(4))+'\n')
            s = unet.get_signals(fname)
            self.assertEqual((s.rxtime[0], s.fc[0], s.fs[0], s.baseband[0]), (5000, 12000, 24000.5, True))
            signals = []
            unet.read_signals(fname, lambda hdr, x: signals.append((hdr['rxtime'], hdr['fc'], hdr['fs'], hdr['baseband'], list(x))))
            self.assertEqual(signals, [(5000, 12000, 24000.5, True, [0+1j, 2+3j])])
            with open(fname, 'w') as f:
                f.write('1000|RxBasebandSignalNtf:INFORM[adc:2 rxStartTime:7000 fc:1.2E4 fs:24000.0 (2 baseband samples)]\n')
                f.write(encode(range(4))+'\n')
                f.write('2000|RxBasebandSignalNtf:INFORM[fc:0.0 fs:96000.0 channels:2 (2 passband samples)]\n')
                f.write(encode(range(4))+'\n')
            s = unet.get_signals(fname)
            self.assertEqual(list(s.adc), [2, 1])
            self.assertEqual(list(s.rxtime), [7000, 2000])
            self.assertEqual(list(s.fc), [12000, 0])
            self.assertEqual(list(s.channels), [1, 2])
            self.assertEqual(list(s.baseband), [True, False])
            signals = []
            unet.read_signals(fname, lambda hdr, x: signals.append((hdr['adc'], hdr['rxtime'], hdr['fc'], x.shape)))
            self.assertEqual(signals, [(2, 7000, 12000, (2,)), (1, 2000, 0, (2, 2))])
            with open(fname, 'w') as f:
                f.write('1500|some other log entry\n')
            self.assertIsNone(unet.get_signals(fname))

class SignalTestSuite(MyTestCase):

    def test_time(self):
        self.assertArrayEqual(signal.time(1000, 500), np.arange(1000)/500.0)
        self.assertArrayEqual(signal.time(np.zeros(1000), 500), np.arange(1000)/500.0)

    def test_cw(self):
        self.assertArrayEqual(signal.cw(10000, 0.1, 50000), np.sin(2*np.pi*10000*np.arange(5000, dtype=np.float64)/50000), precision=6)
        self.assertArrayEqual(signal.cw(10000, 0.1, 50000, complex_output=True), np.exp(2j*np.pi*10000*np.arange(5000, dtype=np.complex128)/50000), precision=6)
        self.assertArrayEqual(signal.cw(10000, 0.1, 50000, ('tukey', 0.1)), sp.windows.tukey(5000, 0.1)*np.sin(2*np.pi*10000*np.arange(5000, dtype=np.float64)/50000), precision=2)

    def test_sweep(self):
        self.assertArrayEqual(signal.sweep(5000, 10000, 0.1, 50000), sp.chirp(np.arange(5000, dtype=np.float64)/50000, 5000, 0.1, 10000, 'linear'))
        self.assertArrayEqual(signal.sweep(5000, 10000, 0.1, 50000, 'hyperbolic'), sp.chirp(np.arange(5000, dtype=np.float64)/50000, 5000, 0.1, 10000, 'hyperbolic'))
        self.assertArrayEqual(signal.sweep(5000, 10000, 0.1, 50000, window=('tukey', 0.1)), sp.windows.tukey(5000, 0.1)*sp.chirp(np.arange(5000, dtype=np.float64)/50000, 5000, 0.1, 10000), precision=2)

    def test_envelope(self):
        x = np.random.normal(0, 1, 1000)
        self.assertArrayEqual(signal.envelope(x), np.abs(sp.hilbert(x)))

    def test_mseq(self):
        # we only test until 16, as longer sequences are too slow!
        for j in range(2, 17):
            x = signal.mseq(j)
            self.assertArrayEqual(np.abs(x), np.ones(len(x)))
            x_fft = np.fft.fft(x)
            y = np.fft.ifft(x_fft*x_fft.conj()).real
            self.assertApproxEqual(y[0], len(x), precision=6)
            self.assertArrayEqual(y[1:], -1, 'mseq(%d)'%(j), precision=6)

    def test_mseq_keeps_taps(self):
        taps = [0, 6]
        x = signal.mseq(taps)
        self.assertEqual(taps, [0, 6])
        self.assertArrayEqual(x, signal.mseq(7))
        self.assertArrayEqual(signal.mseq((0, 6)), x)

    def test_gmseq(self):
        # we only test until 16, as longer sequences are too slow!
        for j in range(2, 17):
            x = signal.gmseq(j)
            self.assertArrayEqual(np.abs(x), np.ones(len(x)), precision=6)
            x_fft = np.fft.fft(x)
            y = np.abs(np.fft.ifft(x_fft*x_fft.conj()))
            self.assertApproxEqual(y[0], len(x), precision=6)
            self.assertArrayEqual(y[1:], 0, 'gmseq(%d)'%(j), precision=6)

    def test_bb2pb2bb(self):
        x = signal.bb2pb(np.ones(1024), 18000, 27000, 108000)
        self.assertArrayEqual(x[108:-108], np.sqrt(2)*np.cos(2*np.pi*27000*signal.time(x,108000))[108:-108], precision=3)
        x = np.random.normal(0, 1, 1024) + 1j*np.random.normal(0, 1, 1024)
        y = signal.bb2pb(x,  18000, 27000, 108000)
        z = signal.pb2bb(y, 108000, 27000,  18000)
        d = z[18:-18]-x[18:-18]
        self.assertLess(10*np.log10(np.mean(d*np.conj(d))), -25)
        self.assertArrayEqual(d, np.zeros_like(d), precision=1)

    def test_pb2bb_same_rate(self):
        x = signal.cw(100, 1, 1000, window='hann')
        y = signal.pb2bb(x, 1000, 100)
        self.assertArrayEqual(signal.pb2bb(x, 1000, 100, 1000), y)
        self.assertArrayEqual(np.sqrt(2)*np.abs(y[100:-100]), signal.envelope(x)[100:-100], precision=2)

    def test_pb2bb_slightly_lower_rate(self):
        x = signal.cw(100, 1, 1000, window='hann')
        y = signal.pb2bb(x, 1000, 100, 900)
        self.assertEqual(y.shape, (900,))
        self.assertArrayEqual(np.sqrt(2)*np.abs(y[90:-90]), signal.envelope(signal.cw(100, 1, 900, window='hann'))[90:-90], precision=2)

    def test_bb2pb_several_signals(self):
        x = np.random.normal(0, 1, (3, 100)) + 1j*np.random.normal(0, 1, (3, 100))
        for fs in (None, 72000):
            y = np.array([signal.bb2pb(xi, 18000, 27000, fs) for xi in x])
            self.assertArrayEqual(signal.bb2pb(x, 18000, 27000, fs), y, precision=6)
            self.assertArrayEqual(signal.bb2pb(x.T, 18000, 27000, fs, axis=0), y.T, precision=6)

    def test_mfilter(self):
        x = np.random.normal(0, 1, 1000)
        y = signal.mfilter(x, np.pad(x, 10, 'constant'))
        self.assertEqual(len(y), 1020)
        self.assertEqual(np.argmax(y), 10)
        self.assertLess(np.max(y[:10]), np.max(y)/8)
        self.assertLess(np.max(y[11:]), np.max(y)/8)

    def test_lfilter0(self):
        x = np.random.normal(0, 1, 1000)
        hb = np.array([0, 0, 1, 0], dtype=np.float64)
        self.assertArrayEqual(x, signal.lfilter0(hb, 1, x))

    def test_lfilter0_several_signals(self):
        x = np.random.normal(0, 1, (3, 1000))
        for hb, ha in ((sp.firwin(31, 0.5), 1), sp.iirfilter(2, 0.3, btype='lowpass')):
            y = np.array([signal.lfilter0(hb, ha, xi) for xi in x])
            self.assertArrayEqual(signal.lfilter0(hb, ha, x), y, precision=6)
            self.assertArrayEqual(signal.lfilter0(hb, ha, x.T, axis=0), y.T, precision=6)

    def test_lfilter_gen(self):
        x = np.random.normal(0, 1, 1000)
        hb = np.array([0, 0, 1, 0], dtype=np.float64)
        f = signal.lfilter_gen(hb, 1)
        y = [f.send(v) for v in x]
        self.assertArrayEqual(np.append([0, 0], x[:-2]), y)
        hb, ha = sp.iirfilter(4, 0.01, btype='lowpass')
        y1 = sp.lfilter(hb, ha, x)
        f = signal.lfilter_gen(hb, ha)
        y2 = [f.send(v) for v in x]
        self.assertArrayEqual(y1, y2, precision=6)

    def test_nco(self):
        nco = signal.nco_gen(27000, 108000, func=np.sin)
        x = [nco.__next__() for i in range(12)]
        x = np.append(x, nco.send(54000))
        x = np.append(x, [nco.__next__() for i in range(4)])
        self.assertArrayEqual(x, [0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1, 1, -1, 1, -1, 1], precision=6)
        fc = np.append([27000]*12, [54000]*5)
        x = signal.nco(fc, 108000, func=np.sin)
        self.assertArrayEqual(x, [0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1, 1, -1, 1, -1, 1], precision=6)

    def test_correlate_periodic(self):
        x = signal.gmseq(8)
        x_fft = np.fft.fft(x)
        y = np.fft.ifft(x_fft*x_fft.conj())
        z = signal.correlate_periodic(x)
        self.assertArrayEqual(y, z, precision=6)
        y = signal.correlate_periodic(x, x)
        self.assertArrayEqual(y, z)

    def test_goertzel(self):
        x1 = signal.cw(64, 1, 512)
        x2 = signal.cw(32, 1, 512)
        g1 = signal.goertzel(64, x1, 512)
        g2 = signal.goertzel(64, x2, 512)
        self.assertApproxEqual(g1, 512/2)
        self.assertApproxEqual(g2, 0)
        g1 = signal.goertzel(32, x1, 512)
        g2 = signal.goertzel(32, x2, 512)
        self.assertApproxEqual(g1, 0)
        self.assertApproxEqual(g2, 512/2)
        x2 = np.append(x2, [0])
        g2 = signal.goertzel(32, x2, 512, True)
        self.assertEqual(g2.size, 513)
        self.assertApproxEqual(np.abs(g2[-1]), 512/2)

    def test_detect_impulses(self):
        nsamp = 1000
        true_ind_imp = np.array([10, 115, 641, 888])
        x = np.zeros((nsamp))
        x[true_ind_imp] = 1
        x += np.random.normal(0, 0.1, nsamp)
        ind_imp, _ = signal.detect_impulses(x, fs=100000, k=10, tdist=1e-3)
        self.assertArrayEqual(true_ind_imp, ind_imp)

    def test_detect_impulses_short_tdist(self):
        x = np.zeros(1000)
        x[[10, 500]] = 1
        ref_ind, ref_h = signal.detect_impulses(x, fs=1000, k=10, tdist=1e-3)
        two_strongest = ref_ind[np.argsort(ref_h)[-2:]]
        self.assertArrayEqual(np.sort(two_strongest), [10, 500])
        for tdist in (0, 1e-6):
            ind_imp, h_imp = signal.detect_impulses(x, fs=1000, k=10, tdist=tdist)
            self.assertArrayEqual(ind_imp, ref_ind)
            self.assertArrayEqual(h_imp, ref_h)

class CommsTestSuite(MyTestCase):

    def test_random_data(self):
        x = comms.random_data(1000)
        self.assertEqual(len(x), 1000)
        self.assertEqual(np.min(x), 0)
        self.assertEqual(np.max(x), 1)
        x = comms.random_data((1000, 2), m=8)
        self.assertEqual(np.shape(x), (1000, 2))
        self.assertEqual(np.min(x), 0)
        self.assertEqual(np.max(x), 7)

    def test_gray_code(self):
        self.assertArrayEqual(comms.gray_code(2), [0, 1])
        self.assertArrayEqual(comms.gray_code(4), [0, 1, 3, 2])
        self.assertArrayEqual(comms.gray_code(8), [0, 1, 3, 2, 6, 7, 5, 4])

    def test_invert_map(self):
        self.assertArrayEqual(comms.invert_map(comms.gray_code(8)), [0, 1, 3, 2, 7, 6, 4, 5])

    def test_sym2bi2sym(self):
        self.assertArrayEqual(comms.sym2bi([1, 2, 7], 8), [0, 0, 1, 0, 1, 0, 1, 1, 1])
        self.assertArrayEqual(comms.bi2sym([1, 0, 1, 1, 0, 1, 0, 0], 4), [2, 3, 1, 0])
        x = comms.random_data(1000, 8)
        self.assertArrayEqual(comms.bi2sym(comms.sym2bi(x, 8), 8), x)

    def test_ook(self):
        x = comms.ook()
        self.assertArrayEqual(x, [0, np.sqrt(2)], precision=4)

    def test_pam(self):
        x = comms.pam(2)
        self.assertArrayEqual(x, [-1, 1], precision=4)
        x = comms.pam(4)
        self.assertEqual(len(x), 4)
        self.assertApproxEqual(np.mean(x), 0, precision=4)
        self.assertApproxEqual(np.std(x), 1, precision=4)
        x = comms.pam(2, centered=False)
        self.assertArrayEqual(x, [0, np.sqrt(2)], precision=4)

    def test_psk(self):
        x = comms.psk(2)
        self.assertArrayEqual(x, [1, -1], precision=4)
        x = comms.psk(4)
        self.assertArrayEqual(np.sqrt(2)*x, [1+1j, -1+1j, 1-1j, -1-1j], precision=4)
        x = comms.psk(4, gray=False)
        self.assertArrayEqual(np.sqrt(2)*x, [1+1j, -1+1j, -1-1j, 1-1j], precision=4)
        x = comms.psk(8)
        self.assertArrayEqual(np.abs(x), np.ones(8), precision=4)
        self.assertEqual(len(comms.psk(6, gray=False)), 6)
        with self.assertRaisesRegex(ValueError, 'Gray'):
            comms.psk(6)

    def test_qam_gray_size(self):
        self.assertEqual(len(comms.qam(36, gray=False)), 36)
        with self.assertRaisesRegex(ValueError, 'Gray'):
            comms.qam(36)

    def test_qam(self):
        for m in [16, 64]:
            x = comms.qam(m)
            self.assertEqual(len(x), m)
            self.assertApproxEqual(np.mean(x), 0, precision=4)
            self.assertApproxEqual(np.std(x), 1, precision=4)
            self.assertEqual(len(set(np.round(x, 6))), m)
            spacing = np.min(np.abs(x[1:]-x[0]))
            for i in range(m):
                for k in range(m):
                    if np.abs(np.abs(x[i]-x[k])-spacing) < 1e-6:
                        self.assertEqual(bin(i^k).count('1'), 1)
        x = comms.qam(16, gray=False)
        self.assertArrayEqual(x[:5]*np.sqrt(2.5), [-1.5-1.5j, -1.5-0.5j, -1.5+0.5j, -1.5+1.5j, -0.5-1.5j], precision=6)
        with self.assertRaises(ValueError):
            comms.qam(8)

    def test_fsk(self):
        x = comms.fsk(2, 4)
        self.assertEqual(x.shape, (2, 4))
        self.assertArrayEqual(x, np.array([[1, 1j, -1, -1j], [1, -1j, -1, 1j]]), precision=4)
        x = comms.fsk(2, 8)
        self.assertEqual(x.shape, (2, 8))
        self.assertArrayEqual(x, np.array([[1, 1j, -1, -1j, 1, 1j, -1, -1j], [1, -1j, -1, 1j, 1, -1j, -1, 1j]]), precision=4)
        x = comms.fsk(4, 8)
        self.assertEqual(x.shape, (4, 8))

    def test_modulation(self):
        x = comms.random_data(1000)
        y = comms.modulate(x, comms.psk())
        self.assertArrayEqual(np.abs(y), np.ones(1000), precision=4)
        z = comms.demodulate(y, comms.psk())
        self.assertArrayEqual(x, z)
        x = comms.random_data(1000, m=4)
        y = comms.modulate(x, comms.psk(4))
        self.assertArrayEqual(np.abs(y), np.ones(1000), precision=4)
        z = comms.demodulate(y, comms.psk(4))
        self.assertArrayEqual(x, z)
        y = comms.diff_encode(comms.modulate(x, comms.psk(4))) * 1j
        z = comms.demodulate(comms.diff_decode(y), comms.psk(4))
        self.assertArrayEqual(x, z)
        y = comms.modulate(comms.random_data(1000), comms.fsk(2, 4))
        self.assertEqual(len(y), 4000)
        self.assertArrayEqual(np.abs(y), np.ones(4000), precision=4)
        for m, n in [(2, 4), (4, 8), (8, 8)]:
            fsk = comms.fsk(m, n)
            x1 = comms.random_data(1000, m)
            self.assertArrayEqual(comms.demodulate(comms.modulate(x1, fsk), fsk), x1)
        y = comms.modulate(x, comms.pam(m=4, centered=False))
        z = comms.demodulate(-y, comms.pam(m=4, centered=False))
        self.assertArrayEqual(x, z)

    def test_diff(self):
        self.assertArrayEqual(comms.diff_encode([1, 1, -1, -1, -1, 1]), [ 1,  1,  1, -1,  1,  -1, -1])
        x = [1, 1, -1, -1j, -1j, 1j, 1, -1, -1j, 1]
        self.assertArrayEqual(comms.diff_decode(comms.diff_encode(x)), x)
        self.assertArrayEqual(comms.diff_decode(comms.diff_encode(x)*1j), x)

    def test_awgn(self):
        x = np.zeros(10000)
        self.assertApproxEqual(20*np.log10(1/np.std(comms.awgn(x, 10))), 10, precision=0)
        x = np.random.normal(0,1,10000)
        self.assertApproxEqual(20*np.log10(1/np.std(comms.awgn(x, 20)-x)), 20, precision=0)
        x = np.random.normal(0,1,10000) + 1j*np.random.normal(0,1,10000)
        self.assertApproxEqual(20*np.log10(1/np.std(comms.awgn(x, 6)-x)), 6, precision=0)
        x = 10*np.random.normal(0,1,10000)
        self.assertApproxEqual(20*np.log10(10/np.std(comms.awgn(x, 6, measured=True)-x)), 6, precision=0)
        x = 10*np.random.normal(0,1,10000) + 10j*np.random.normal(0,1,10000)
        self.assertApproxEqual(20*np.log10(10*np.sqrt(2)/np.std(comms.awgn(x, 6, measured=True)-x)), 6, precision=0)

    def test_awgn_complex_types(self):
        for dtype in (np.complex64, np.complex128):
            noise = comms.awgn(np.zeros(10000, dtype=dtype), 6)
            self.assertApproxEqual(20*np.log10(1/np.std(noise.real)), 9, precision=0)
            self.assertApproxEqual(20*np.log10(1/np.std(noise.imag)), 9, precision=0)

    def test_ser_ber(self):
        x = comms.random_data(1000, m=2)
        self.assertEqual(comms.ser(x, x), 0)
        self.assertEqual(comms.ber(x, x), 0)
        y = np.array(x)
        y[50:150] = 1-y[50:150]
        self.assertEqual(comms.ber(y, x), 0.1)
        x = comms.random_data(1000, m=4)
        self.assertEqual(comms.ser(x, x), 0)
        self.assertRaises(ValueError, comms.ber, x, x)
        self.assertEqual(comms.ber(x, x, m=4), 0)
        y = np.array(x)
        y[50:150] = y[50:150]^1
        y[75:175] = y[75:175]^2
        self.assertEqual(comms.ber(y, x, m=4), 0.1)

    def test_rcosfir(self):
        # validation against MATLAB rcosdesign() generated filters
        self.assertArrayEqual(comms.rcosfir(0.25, 4, 11),  [-0.0017, -0.0021,  0.0000,  0.0044,  0.0083,  0.0076, -0.0000, -0.0121, -0.0210,
                                                            -0.0181,  0.0000,  0.0264,  0.0447,  0.0379, -0.0000, -0.0553, -0.0959, -0.0848,
                                                             0.0000,  0.1499,  0.3240,  0.4632,  0.5164,  0.4632,  0.3240,  0.1499,  0.0000,
                                                            -0.0848, -0.0959, -0.0553, -0.0000,  0.0379,  0.0447,  0.0264,  0.0000, -0.0181,
                                                            -0.0210, -0.0121, -0.0000,  0.0076,  0.0083,  0.0044,  0.0000, -0.0021, -0.0017], precision=4)
        self.assertArrayEqual(comms.rrcosfir(0.25, 4, 11), [ 0.0046,  0.0014, -0.0038, -0.0057, -0.0015,  0.0064,  0.0106,  0.0050, -0.0091,
                                                            -0.0213, -0.0188,  0.0030,  0.0327,  0.0471,  0.0265, -0.0275, -0.0852, -0.0994,
                                                            -0.0321,  0.1189,  0.3109,  0.4716,  0.5342,  0.4716,  0.3109,  0.1189, -0.0321,
                                                            -0.0994, -0.0852, -0.0275,  0.0265,  0.0471,  0.0327,  0.0030, -0.0188, -0.0213,
                                                            -0.0091,  0.0050,  0.0106,  0.0064, -0.0015, -0.0057, -0.0038,  0.0014,  0.0046], precision=4)

    def test_rcosfir_no_rolloff(self):
        # without excess bandwidth, both filters are sinc pulses
        x = np.sinc(np.arange(-20, 21)/4)
        x /= np.sqrt(np.sum(x**2))
        self.assertArrayEqual(comms.rcosfir(0, 4, 10), x, precision=8)
        self.assertArrayEqual(comms.rrcosfir(0, 4, 10), x, precision=8)
        self.assertArrayEqual(comms.rcosfir(1e-6, 4, 10), x, precision=6)
        self.assertArrayEqual(comms.rrcosfir(1e-6, 4, 10), x, precision=6)

    def test_updown_rrc_conversion(self):
        x = comms.upconvert(np.ones(1024), 6, fc=27000, fs=108000)
        self.assertArrayEqual(x[108:-108], np.sqrt(2./6)*np.cos(2*np.pi*27000*signal.time(x,108000))[108:-108], precision=3)
        x = np.random.normal(0, 1, 1024) + 1j*np.random.normal(0, 1, 1024)
        rrcp = comms.rrcosfir(0.25, 6)
        y = comms.upconvert(x,  6, fc=0.5, g=rrcp)
        z = comms.downconvert(y, 6, fc=0.5, g=rrcp)
        delay = int((len(z)-len(x))/2)
        d = z[delay:-delay]-x
        self.assertLess(10*np.log10(np.mean(d*np.conj(d))), -40)
        self.assertArrayEqual(d.real, np.zeros_like(d, dtype=np.float64), precision=1)
        self.assertArrayEqual(d.imag, np.zeros_like(d, dtype=np.float64), precision=1)

    def test_updown_rect_conversion(self):
        x = np.random.normal(0, 1, 1024) + 1j*np.random.normal(0, 1, 1024)
        y = comms.upconvert(x,  16, fc=0.5)
        z = comms.downconvert(y, 16, fc=0.5)
        d = z-x
        self.assertLess(10*np.log10(np.mean(d*np.conj(d))), -10)
        self.assertArrayEqual(d.real, np.zeros_like(d, dtype=np.float64), precision=1)
        self.assertArrayEqual(d.imag, np.zeros_like(d, dtype=np.float64), precision=1)

class BeamformerTestSuite(MyTestCase):

    def test_normalize(self):
        x = np.empty((10, 1024), dtype=np.complex128)
        for i in range(10):
            x[i,:] = np.random.normal(0, 1, 1024)*2*i - 1j*np.random.normal(0, 1, 1024)*i + i + i*0.5j
        y = bf.normalize(x, unit_variance=False)
        self.assertArrayEqual(np.mean(y, axis=-1), np.zeros(10), precision=6)
        v = np.mean(np.var(x, axis=-1))
        self.assertArrayEqual(np.var(y, axis=-1), [0, v, v, v, v, v, v, v, v, v], precision=6)
        y = bf.normalize(x, unit_variance=True)
        self.assertArrayEqual(np.mean(y, axis=-1), np.zeros(10), precision=6)
        self.assertArrayEqual(np.var(y, axis=-1), [0, 1, 1, 1, 1, 1, 1, 1, 1, 1], precision=6)

    def test_stft(self):
        x = np.ones((5, 1024))
        y = bf.stft(x, 64)
        self.assertEqual(y.shape, (5, 16, 64))
        self.assertArrayEqual(y[:,:,0], np.sqrt(64)*np.ones((5, 16)))
        self.assertArrayEqual(y[:,:,1:], np.zeros((5, 16, 63)))
        y = bf.stft(x, 64, 32)
        self.assertEqual(y.shape, (5, 31, 64))
        self.assertArrayEqual(y[:,:,0], np.sqrt(64)*np.ones((5, 31)))
        self.assertArrayEqual(y[:,:,1:], np.zeros((5, 31, 63)))
        y = bf.stft(x, 64, window='hann')
        self.assertEqual(y.shape, (5, 16, 64))
        self.assertArrayEqual(y[:,:,0], np.sqrt(16)*np.ones((5, 16)), precision=0)
        self.assertArrayEqual(y[0,0,:], np.fft.fft(sp.get_window('hann', 64))/np.sqrt(64))
        self.assertArrayEqual(x, np.ones((5, 1024)))

    def test_stft_complex(self):
        x = np.exp(2j*np.pi*np.outer(np.ones(5), np.arange(1024))*3/64)
        for overlap in [0, 32]:
            y = bf.stft(x, 64, overlap)
            z = np.zeros((5, y.shape[1], 64))
            z[:,:,3] = np.sqrt(64)
            self.assertArrayEqual(np.abs(y), z, precision=6)

    def test_steering_plane_wave(self):
        x = bf.steering_plane_wave(np.linspace(0, 5, 11), 1, 0)
        self.assertArrayEqual(x, np.zeros((1, 11)))
        x = bf.steering_plane_wave(np.linspace(0, 5, 11), 1, [-np.pi/2, np.pi/4])
        self.assertEqual(x.shape, (2, 11))
        self.assertArrayEqual(x[0], -np.linspace(2.5, -2.5, 11))
        self.assertArrayEqual(x[1], -np.linspace(-2.5, 2.5, 11)/np.sqrt(2))
        pos = [[0.0, 0], [0.5, 0], [1.0, 0], [1.5, 0], [2.0, 0]]
        x = bf.steering_plane_wave(pos, 1, [[-np.pi/2, 0], [np.pi/4, 0]])
        self.assertEqual(x.shape, (2, 5))
        self.assertArrayEqual(x[0], -np.linspace(1, -1, 5))
        self.assertArrayEqual(x[1], -np.linspace(-1, 1, 5)/np.sqrt(2))
        pos = [[0, 0.0], [0, 0.5], [0, 1.0], [0, 1.5], [0, 2.0]]
        x = bf.steering_plane_wave(pos, 1, [[0, -np.pi/2], [0, np.pi/4]])
        self.assertEqual(x.shape, (2, 5))
        self.assertArrayEqual(x[0], -np.linspace(1, -1, 5))
        self.assertArrayEqual(x[1], -np.linspace(-1, 1, 5)/np.sqrt(2))
        pos = [[0.0, 0, 0], [0.5, 0, 0], [1.0, 0, 0], [1.5, 0, 0], [2.0, 0, 0]]
        x = bf.steering_plane_wave(pos, 1, [[np.pi, 0], [np.pi/4, 0]])
        self.assertEqual(x.shape, (2, 5))
        self.assertArrayEqual(x[0], -np.linspace(1, -1, 5))
        self.assertArrayEqual(x[1], -np.linspace(-1, 1, 5)/np.sqrt(2), precision=6)
        x = bf.steering_plane_wave(pos, 2, [[np.pi, 0], [np.pi/4, 0]])
        self.assertEqual(x.shape, (2, 5))
        self.assertArrayEqual(x[0], -np.linspace(1, -1, 5)/2)
        self.assertArrayEqual(x[1], -np.linspace(-1, 1, 5)/np.sqrt(2)/2, precision=6)

    def test_delay_and_sum(self):
        sd = bf.steering_plane_wave(np.linspace(0, 5, 11), 1500, np.linspace(-np.pi/2, np.pi/2, 181))
        z = signal.cw(1500, 1, 84850)                          # 1.5 kHz passband signal from -45 deg
        y = np.zeros((11, z.shape[0]))
        for i in range(11):
            y[i,20*i:-1] = z[:-20*i-1]
        x = bf.delay_and_sum(y, 84850, sd)
        self.assertEqual(x.shape, (181, z.shape[0]-2*int(np.rint(2.5/1500*84850))))
        self.assertEqual((x**2).sum(axis=-1).argmax(), 45)

    def test_delay_and_sum_shading(self):
        fs, fc = 48000, 1000
        sd = bf.steering_plane_wave(np.linspace(0, 5, 11), 1500, np.array([0, np.pi/6]))
        t = np.arange(fs)/fs
        x = np.array([np.cos(2*np.pi*fc*(t-d)) for d in sd[1]])
        x1 = np.array([np.exp(2j*np.pi*fc*(t[:48]-d)) for d in sd[1]])
        np.testing.assert_allclose(bf.delay_and_sum(x, fs, sd, 'boxcar'), bf.delay_and_sum(x, fs, sd))
        for shading in [None, 'boxcar', 'hann', 'hamming']:
            y = bf.delay_and_sum(x, fs, sd, shading)
            np.testing.assert_allclose(np.mean(y[1]**2), bf.bartlett(x1, fc, sd, shading)[1]/2, rtol=0.01)

    def test_bartlett(self):
        sd = bf.steering_plane_wave(np.linspace(0, 5, 11), 1500, np.linspace(-np.pi/2, np.pi/2, 181))
        x = bf.bartlett(np.ones(11), 1500, sd)
        self.assertEqual(x.shape, (181,))
        self.assertEqual(np.argmax(x), 90)
        x = bf.bartlett(np.ones(11), 1500, sd, shading='hann')
        self.assertEqual(x.shape, (181,))
        self.assertEqual(np.argmax(x), 90)
        y = np.exp(-2j*np.pi*np.linspace(2.5, -2.5, 11)/np.sqrt(2))   # baseband signal from +45 deg
        x = bf.bartlett(y, 1500, sd)
        self.assertEqual(np.argmax(x), 135)
        z = signal.cw(1500, 1, 8485)                          # 1.5 kHz passband signal from -45 deg
        y = np.zeros((11, z.shape[0]))
        for i in range(11):
            y[i,2*i:-1] = z[:-2*i-1]
        y1 = signal.pb2bb(y, 8485, 1500, 1000)
        x = bf.bartlett(y1, 1500, sd)
        self.assertEqual(x.shape, (181,))
        self.assertEqual(np.argmax(x), 45)
        x = bf.broadband(y1, 1000, 4, sd, f0=1500)
        self.assertEqual(x.shape, (181, 250))
        self.assertEqual(np.argmax(x[:,10]), 45)
        x = bf.broadband(y, 8485, 256, sd)
        self.assertEqual(x.shape, (181, 33))
        self.assertEqual(np.argmax(x.mean(axis=-1)), 45)
        y1 = signal.pb2bb(y, 8485, 1250, 1000)
        x = bf.broadband(y1, 1000, 16, sd, f0=1250)
        self.assertEqual(np.argmax(x[:,10]), 45)
        x1 = bf.broadband(y1, 1000, 16, sd, f0=1250, overlap=8)
        self.assertArrayEqual(x1[:,::2], x, precision=6)

    def test_broadband_real(self):
        fs = 8000
        rng = np.random.default_rng(1)
        sd = bf.steering_plane_wave(np.arange(4)*0.05, 1500, np.deg2rad(np.linspace(-90, 90, 7)))
        nyquist = np.cos(np.pi*np.arange(1008))
        x = rng.normal(size=(4, 1008)) + 1 + 0.5*nyquist
        for nfft in (16, 21, 64):
            for beamformer in (bf.bartlett, bf.capon):
                half_spectrum = bf.broadband(x, fs, nfft, sd, beamformer=beamformer)
                whole_spectrum = bf.broadband(x, fs, nfft, sd, f0=1e-9, beamformer=beamformer)
                np.testing.assert_allclose(half_spectrum, whole_spectrum, rtol=1e-6)
        for x in (np.ones(64), nyquist[:64]):
            y = bf.broadband(x[np.newaxis,:], fs, 16, np.zeros((1, 1)))
            np.testing.assert_allclose(y, 16)
        y = bf.broadband(nyquist[np.newaxis,:64], fs, 16, np.zeros((1, 1)), fmin=3000)
        np.testing.assert_allclose(y, 16)
        y = bf.broadband(nyquist[np.newaxis,:64], fs, 16, np.zeros((1, 1)), fmax=3000)
        np.testing.assert_allclose(y, 0, atol=1e-12)

    def test_bartlett_beampattern(self):
        sd = bf.steering_plane_wave(np.linspace(0, 5, 11), 1500, np.linspace(-np.pi/2, np.pi/2, 181))
        x = bf.bartlett_beampattern(90, 1500, sd)
        self.assertEqual(x.shape, (181,))
        self.assertEqual(np.argmax(x), 90)
        self.assertApproxEqual(x[90], 1.0, precision=6)
        x = bf.bartlett_beampattern(135, 1500, sd)
        self.assertEqual(x.shape, (181,))
        self.assertEqual(np.argmax(x), 135)
        self.assertApproxEqual(x[135], 1.0, precision=6)

    def test_capon(self):
        sd = bf.steering_plane_wave(np.linspace(0, 5, 11), 1500, np.linspace(-np.pi/2, np.pi/2, 181))
        x = bf.capon(np.ones(11), 1500, sd)
        self.assertEqual(x.shape, (181,))
        self.assertEqual(np.argmax(x), 90)
        y = np.exp(-2j*np.pi*np.linspace(2.5, -2.5, 11)/np.sqrt(2))   # baseband signal from +45 deg
        x = bf.capon(y, 1500, sd)
        self.assertEqual(np.argmax(x), 135)
        z = signal.cw(1500, 1, 8485)                          # 1.5 kHz passband signal from -45 deg
        y = np.zeros((11, z.shape[0]))
        for i in range(11):
            y[i,2*i:-1] = z[:-2*i-1]
        y1 = signal.pb2bb(y, 8485, 1500, 1000)
        x = bf.capon(y1, 1500, sd)
        self.assertEqual(x.shape, (181,))
        self.assertEqual(np.argmax(x), 45)
        x = bf.broadband(y1, 1000, 4, sd, f0=1500, beamformer=bf.capon)
        self.assertEqual(x.shape, (181, 250))
        self.assertEqual(np.argmax(x[:,10]), 45)
        x = bf.broadband(y, 8485, 256, sd, beamformer=bf.capon)
        self.assertEqual(x.shape, (181, 33))
        print(x.mean(axis=-1))
        self.assertLess(np.abs(np.argmax(x.mean(axis=-1))-45), 2)    # seems to give a result off by 1 deg
        y1 = signal.pb2bb(y, 8485, 1250, 1000)
        x = bf.broadband(y1, 1000, 16, sd, f0=1250, beamformer=bf.capon)
        self.assertEqual(np.argmax(x[:,10]), 45)

    def test_music(self):
        sd = bf.steering_plane_wave(np.linspace(0, 5, 11), 1500, np.linspace(-np.pi/2, np.pi/2, 181))
        x = bf.music(np.ones(11), 1500, sd, nsignals=3)
        self.assertEqual(x.shape, (181,))
        self.assertEqual(np.argmax(x), 90)
        y = np.exp(-2j*np.pi*np.linspace(2.5, -2.5, 11)/np.sqrt(2))   # baseband signal from +45 deg
        x = bf.music(y, 1500, sd)
        self.assertEqual(np.argmax(x), 135)
        z = signal.cw(1500, 1, 8485)                          # 1.5 kHz passband signal from -45 deg
        y = np.zeros((11, z.shape[0]))
        for i in range(11):
            y[i,2*i:-1] = z[:-2*i-1]
        y1 = signal.pb2bb(y, 8485, 1500, 1000)
        x = bf.music(y1, 1500, sd)
        self.assertEqual(x.shape, (181,))
        self.assertEqual(np.argmax(x), 45)
        x = bf.broadband(y1, 1000, 4, sd, f0=1500, beamformer=bf.music)
        self.assertEqual(x.shape, (181, 250))
        self.assertEqual(np.argmax(x[:,10]), 45)
        x = bf.broadband(y, 8485, 256, sd, beamformer=bf.music, nsignals=1)
        self.assertEqual(x.shape, (181, 33))
        print(x.mean(axis=-1))
        self.assertLess(np.abs(np.argmax(x.mean(axis=-1))-45), 3)    # seems to give a result off by 2 deg
        x = bf.broadband(y, 8485, 256, sd, beamformer=bf.music, nsignals=3)
        self.assertEqual(x.shape, (181, 33))
        print(x.mean(axis=-1))
        self.assertEqual(np.argmax(x.mean(axis=-1)),45)
        y1 = signal.pb2bb(y, 8485, 1250, 1000)
        x = bf.broadband(y1, 1000, 16, sd, f0=1250, beamformer=bf.music)
        self.assertEqual(np.argmax(x[:,10]), 45)

class StableTestSuite(MyTestCase):

    def test_sstabfit(self):
        for alpha in [1.2, 1.5, 1.8]:
            x = stable.rnd(alpha, scale=2, loc=3, size=200000)
            a, c, delta = stable.sstabfit(x)
            self.assertLess(np.abs(a-alpha), 0.1)
            self.assertLess(np.abs(c-2), 0.1)
            self.assertLess(np.abs(delta-3), 0.1)
        a, c, delta = stable.sstabfit(np.random.normal(1, 2, 200000))
        self.assertEqual(a, 2)
        self.assertLess(np.abs(c-2*np.sqrt(2)/2), 0.1)
        self.assertLess(np.abs(delta-1), 0.1)

    def test_rnd(self):
        t = np.array([0.25, 0.5, 1.0, 2.0])
        for alpha in [0.5, 0.8, 1.2, 1.5, 1.9]:
            for beta in [-1, -0.5, 0, 0.5, 1]:
                x = stable.rnd(alpha, beta, scale=2, loc=3, size=200000)
                empirical_cf = np.mean(np.exp(1j*np.outer(t, x)), axis=1)
                cf = np.exp(3j*t - (2*t)**alpha * (1-1j*beta*np.tan(np.pi*alpha/2)))
                self.assertLess(np.max(np.abs(empirical_cf-cf)), 0.02)

    def test_rnd_small_skew(self):
        for alpha in [0.5, 0.8, 1.2, 1.5, 1.9]:
            np.random.seed(0)
            x = stable.rnd(alpha, 0, size=1000)
            np.random.seed(0)
            y = stable.rnd(alpha, 1e-9, size=1000)
            np.testing.assert_allclose(x, y, rtol=1e-3, atol=1e-6)

if __name__ == '__main__':
    unittest.main()
