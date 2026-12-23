from typing import ClassVar

import numpy as np
import pytest

from pnicer import Colors, Photometry


def _simple_photometry(**overrides):
    data = {
        "magnitudes": {
            "J": np.array([15.0, 14.0, 16.0, np.nan]),
            "H": np.array([14.5, np.nan, 15.5, 14.0]),
            "Ks": np.array([14.2, 13.5, np.nan, 13.8]),
        },
        "errors": {
            "J": np.array([0.05, 0.04, 0.06, 0.05]),
            "H": np.array([0.04, 0.04, 0.05, 0.04]),
            "Ks": np.array([0.06, 0.05, 0.06, 0.05]),
        },
        "extinction": {"J": 2.5, "H": 1.55, "Ks": 1.0},
    }
    data.update(overrides)
    return Photometry(**data)


class TestPhotometry:
    def test_basic_properties(self):
        phot = _simple_photometry()
        assert phot.n_sources == 4
        assert phot.n_bands == 3
        assert phot.n_colors == 2
        assert phot.color_names == ("J-H", "H-Ks")
        assert np.allclose(phot.reddening_vector, [0.95, 0.55])

    def test_colors_nan_propagation(self):
        colors = _simple_photometry().colors
        assert np.allclose(colors[0], [0.5, 0.3])
        assert np.isnan(colors[1]).all()  # H missing -> both colors gone
        assert np.isnan(colors[2, 1]) and np.isfinite(colors[2, 0])

    def test_pattern_groups_complete(self):
        groups = {g.key: g for g in _simple_photometry().pattern_groups()}
        complete = groups[(0, 1, 2)]
        assert np.array_equal(complete.indices, [0])
        assert np.allclose(complete.projection, np.eye(2))
        # Tridiagonal error covariance (Lombardi 2018, Eq. 6)
        cov = complete.covariances[0]
        assert np.isclose(cov[0, 0], 0.05**2 + 0.04**2)
        assert np.isclose(cov[1, 1], 0.04**2 + 0.06**2)
        assert np.isclose(cov[0, 1], -(0.04**2))

    def test_pattern_groups_chained_gap(self):
        """A missing middle band chains the color across the gap."""
        groups = {g.key: g for g in _simple_photometry().pattern_groups()}
        gap = groups[(0, 2)]  # J and Ks observed, H missing
        assert np.array_equal(gap.indices, [1])
        assert np.allclose(gap.projection, [[1.0, 1.0]])
        assert np.isclose(gap.colors[0, 0], 14.0 - 13.5)
        assert np.isclose(gap.covariances[0, 0, 0], 0.04**2 + 0.05**2)

    def test_pattern_groups_min_dim(self):
        phot = _simple_photometry()
        groups = phot.pattern_groups(min_dim=2)
        assert [g.key for g in groups] == [(0, 1, 2)]

    def test_bad_error_masks_band(self):
        phot = _simple_photometry(
            errors={
                "J": np.array([np.nan, 0.04, 0.06, 0.05]),
                "H": np.array([0.04, 0.04, 0.05, 0.04]),
                "Ks": np.array([0.06, 0.05, 0.06, 0.05]),
            }
        )
        assert not phot.observed_bands[0, 0]
        assert np.isnan(phot.colors[0, 0])
        # raw colors ignore the error masking
        with pytest.warns(DeprecationWarning, match="raw_colors"):
            assert np.isfinite(phot.raw_colors[0, 0])

    def test_validation_errors(self):
        with pytest.raises(ValueError, match="At least two bands"):
            Photometry(
                magnitudes={"J": np.array([1.0])},
                errors={"J": np.array([0.1])},
                extinction={"J": 2.5},
            )
        with pytest.raises(ValueError, match="missing from extinction"):
            _simple_photometry(extinction={"J": 2.5, "H": 1.55})
        with pytest.raises(ValueError, match="equal length"):
            _simple_photometry(
                magnitudes={
                    "J": np.array([15.0]),
                    "H": np.array([14.5, 15.0]),
                    "Ks": np.array([14.2]),
                }
            )

    def test_from_table(self):
        table = {
            "jm": np.array([15.0, 14.0]),
            "je": np.array([0.05, 0.04]),
            "km": np.array([14.0, 13.2]),
            "ke": np.array([0.05, 0.06]),
            "ra": np.array([10.0, 11.0]),
            "dec": np.array([-5.0, -6.0]),
        }
        phot = Photometry.from_table(
            table,
            bands={"J": ("jm", "je"), "Ks": ("km", "ke")},
            extinction={"J": 2.5, "Ks": 1.0},
            lon="ra",
            lat="dec",
        )
        assert phot.n_sources == 2
        assert np.allclose(phot.colors[:, 0], [1.0, 0.8])
        assert phot.coordinates is not None


class TestMaskedInput:
    """Masked entries are missing measurements, whatever value they hide."""

    @staticmethod
    def _table():
        from astropy.table import MaskedColumn, Table

        mask = [False, True, False]
        return Table(
            {
                "jm": MaskedColumn([15.0, 99.0, 14.0], mask=mask),
                "je": [0.05, 0.05, 0.05],
                "hm": [14.5, 14.4, 13.5],
                "he": MaskedColumn([0.04, 0.04, 0.04], mask=[False, False, True]),
                "km": MaskedColumn([14, 14, 13], mask=False),  # integer column
                "ke": [0.05, 0.05, 0.05],
                "ra": MaskedColumn([10.0, 11.0, 0.0], mask=[False, False, True]),
                "dec": [-5.0, -6.0, -7.0],
            }
        )

    _bands: ClassVar = {"J": ("jm", "je"), "H": ("hm", "he"), "Ks": ("km", "ke")}
    _law: ClassVar = {"J": 2.5, "H": 1.55, "Ks": 1.0}

    def test_from_table_masked_columns(self):
        phot = Photometry.from_table(
            self._table(), bands=self._bands, extinction=self._law, lon="ra", lat="dec"
        )
        np.testing.assert_array_equal(
            phot.observed_bands,
            [[True, True, True], [False, True, True], [True, False, True]],
        )
        assert np.isnan(phot.magnitudes[1, 0])
        # The fill value 99 must not produce an extinction of tens of mag
        ext = phot.nicer(color0=np.array([0.5, 0.2])).extinction
        assert np.all(np.abs(ext) < 2)
        ra = np.asarray(phot.coordinates.ra.deg)
        np.testing.assert_array_equal(np.isfinite(ra), [True, True, False])

    def test_constructor_masked_arrays(self):
        mags = np.ma.masked_values([15.0, 99.0], 99.0)
        errs = np.array([0.05, 0.05])
        phot = Photometry(
            magnitudes={"J": mags, "Ks": np.array([14.0, 14.0])},
            errors={"J": errs, "Ks": errs},
            extinction={"J": 2.5, "Ks": 1.0},
        )
        assert np.isnan(phot.colors[1, 0])
        assert mags.data[1] == 99.0  # input left untouched
        col = Colors(colors={"a": mags}, errors={"a": errs}, reddening={"a": 1.0})
        assert np.isnan(col.colors[1, 0])

    def test_masked_quantity_column(self):
        from astropy.table import QTable

        table = self._table()
        for name in table.colnames:
            table[name].unit = "deg" if name in ("ra", "dec") else "mag"
        table = QTable(table)
        phot = Photometry.from_table(
            table, bands=self._bands, extinction=self._law, lon="ra", lat="dec"
        )
        assert not phot.observed_bands[1, 0]
        assert not phot.observed_bands[2, 1]

    @pytest.mark.parametrize("mask", [[False, True, False], False])
    @pytest.mark.parametrize("kind", ["quantity", "column", "plain"])
    @pytest.mark.parametrize("lon_unit", ["rad", "hourangle", "deg"])
    def test_masked_coordinates(self, lon_unit, kind, mask):
        """Masked positions become NaN; the others keep the column's unit."""
        from astropy import units as u
        from astropy.table import MaskedColumn, QTable, Table
        from astropy.utils.masked import Masked

        n = 3
        factor = {"rad": 180 / np.pi, "hourangle": 15.0, "deg": 1.0}[lon_unit]
        lon, lat = np.array([1.0, 2.0, 3.0]), np.array([0.1, -999.0, 0.3])
        table = QTable() if kind == "quantity" else Table()
        for name in ("jm", "je", "hm", "he", "km", "ke"):
            table[name] = np.ones(n)
        if not np.any(mask):
            lat[1] = 0.2
        if kind == "quantity":
            table["ra"] = Masked(lon * u.Unit(lon_unit), mask=mask)
            table["dec"] = Masked(lat * u.rad, mask=mask)
            lat_factor = 180 / np.pi
        elif kind == "column":
            table["ra"] = MaskedColumn(lon, mask=mask, unit=lon_unit)
            table["dec"] = MaskedColumn(lat, mask=mask, unit="rad")
            lat_factor = 180 / np.pi
        else:  # without a unit of its own, `unit` applies
            table["ra"] = MaskedColumn(lon, mask=mask)
            table["dec"] = MaskedColumn(lat, mask=mask)
            lat_factor = factor
        phot = Photometry.from_table(
            table,
            bands=self._bands,
            extinction=self._law,
            lon="ra",
            lat="dec",
            unit=lon_unit if kind == "plain" else "deg",
        )
        hidden = np.broadcast_to(mask, n)
        coords = phot.coordinates
        np.testing.assert_allclose(
            np.asarray(coords.ra.deg), np.where(hidden, np.nan, lon * factor)
        )
        np.testing.assert_allclose(
            np.asarray(coords.dec.deg), np.where(hidden, np.nan, lat * lat_factor)
        )

    def test_masked_table_with_sexagesimal_strings(self):
        from astropy.table import MaskedColumn

        table = {name: np.ones(2) for name in ("jm", "je", "km", "ke")}
        table["ra"] = MaskedColumn(["10d30m", "11d"], mask=False)
        table["dec"] = MaskedColumn(["-5d", "-6d"], mask=False)
        phot = Photometry.from_table(
            table,
            bands={"J": ("jm", "je"), "Ks": ("km", "ke")},
            extinction=self._law,
            lon="ra",
            lat="dec",
        )
        np.testing.assert_allclose(phot.coordinates.ra.deg, [10.5, 11.0])

    @pytest.mark.parametrize("kind", ["U", "S", "O"])
    @pytest.mark.parametrize("unit", ["deg", ("hourangle", "deg")])
    def test_masked_sexagesimal_strings(self, unit, kind):
        """Only the valid entries can be parsed; the others are missing."""
        from astropy.table import MaskedColumn

        table = {name: np.ones(3) for name in ("jm", "je", "km", "ke")}
        lon, lat = np.array(["10:30", "", "11:0"]), np.array(["-5:30", "n/a", "-6:0"])
        mask = [False, True, False]
        table["ra"] = MaskedColumn(lon.astype(kind), mask=mask)
        table["dec"] = MaskedColumn(lat.astype(kind), mask=mask)
        phot = Photometry.from_table(
            table,
            bands={"J": ("jm", "je"), "Ks": ("km", "ke")},
            extinction=self._law,
            lon="ra",
            lat="dec",
            unit=unit,
        )
        factor = 1.0 if unit == "deg" else 15.0
        np.testing.assert_allclose(
            phot.coordinates.ra.deg, np.array([10.5, np.nan, 11.0]) * factor
        )
        np.testing.assert_allclose(phot.coordinates.dec.deg, [-5.5, np.nan, -6.0])


class TestFitsInput:
    """Null values and units of the columns must survive the file."""

    BANDS: ClassVar = {"J": ("jm", "e"), "Ks": ("km", "e")}
    LAW: ClassVar = {"J": 2.0, "Ks": 1.0}

    def _read(self, path, columns, **kwargs):
        from astropy.io import fits

        columns = [
            fits.Column("JM", "J", unit="mag", null=999999, array=[13, 999999, 14]),
            fits.Column("km", "E", unit="mag", array=[12.0, 12.0, np.nan]),
            fits.Column("e", "E", array=[0.1, 0.1, 0.1]),
            *columns,
        ]
        fits.BinTableHDU.from_columns(columns).writeto(path)
        options = {"bands": self.BANDS, "extinction": self.LAW, "lon": "x", "lat": "y"}
        return Photometry.from_fits(path, **{**options, **kwargs})

    @pytest.mark.parametrize(
        "tunit, unit, factor",
        [
            ("rad", "deg", 180 / np.pi),
            ("deg", "rad", 1.0),
            (None, "rad", 180 / np.pi),
            ("degrees", "deg", 1.0),  # unknown to astropy
        ],
    )
    def test_nulls_and_units(self, tmp_path, tunit, unit, factor):
        """A null magnitude gave an extinction of 999987 mag, and radians
        were read as degrees."""
        from astropy.io import fits

        columns = [
            fits.Column("x", "D", unit=tunit, array=[1.0, 2.0, np.nan]),
            fits.Column("y", "D", unit=tunit, array=[0.0, 0.5, np.nan]),
        ]
        phot = self._read(tmp_path / "table.fits", columns, unit=unit)
        ext = phot.nicer(color0=np.array([0.0])).extinction
        np.testing.assert_allclose(ext, [1.0, np.nan, np.nan])
        coords = phot.coordinates
        np.testing.assert_allclose(coords.ra.deg, np.array([1.0, 2.0, np.nan]) * factor)
        np.testing.assert_allclose(
            coords.dec.deg, np.array([0.0, 0.5, np.nan]) * factor
        )

    def test_nulls_of_scaled_integers(self, tmp_path):
        """The null value is defined before scaling (here from mmag)."""
        from astropy.io import fits

        path = tmp_path / "table.fits"
        stored = np.array([13000, -9999, 14000])
        hdu = fits.BinTableHDU.from_columns(
            [
                fits.Column("jm", "J", null=-9999, array=stored),
                fits.Column("km", "E", array=[12.0, 12.0, 12.0]),
                fits.Column("e", "E", array=[0.1, 0.1, 0.1]),
            ]
        )
        hdu.header["TSCAL1"], hdu.header["TZERO1"] = 0.001, 0.0
        hdu.writeto(path)
        phot = Photometry.from_fits(path, self.BANDS, self.LAW)
        np.testing.assert_allclose(phot.magnitudes[:, 0], [13.0, np.nan, 14.0])

    def test_nulls_of_ascii_tables(self, tmp_path):
        from astropy.io import fits

        path = tmp_path / "table.fits"
        hdu = fits.TableHDU.from_columns(
            [
                fits.Column("jm", "I6", null="---", array=np.array([13, 77, 14])),
                fits.Column("km", "F6.2", array=np.array([12.0, 12.0, 12.0])),
                fits.Column("e", "F6.2", array=np.array([0.1, 0.1, 0.1])),
            ]
        )
        hdu.writeto(path)
        path.write_bytes(path.read_bytes().replace(b"    77", b"   ---"))
        phot = Photometry.from_fits(path, self.BANDS, self.LAW)
        np.testing.assert_allclose(phot.magnitudes[:, 0], [13.0, np.nan, 14.0])

    @pytest.mark.parametrize("dtype", ["u1", "i2", "u2", "i4", "u4", "i8"])
    def test_nulls_written_by_astropy(self, tmp_path, dtype):
        from astropy.table import MaskedColumn, Table

        path = tmp_path / "table.fits"
        table = Table({"km": np.full(3, 12.0), "e": np.full(3, 0.1)})
        table["jm"] = MaskedColumn(np.array([13, 77, 14], dtype), mask=[0, 1, 0])
        table.write(path)
        phot = Photometry.from_fits(path, self.BANDS, self.LAW)
        np.testing.assert_allclose(phot.magnitudes[:, 0], [13.0, np.nan, 14.0])

    def test_strings_with_nulls(self, tmp_path):
        from astropy.io import fits

        columns = [
            fits.Column("x", "9A", array=["10h30m", "", "11h"]),
            fits.Column("y", "9A", unit='"d:m:s"', array=["-5:30", "", "6"]),
        ]
        coords = self._read(tmp_path / "table.fits", columns).coordinates
        np.testing.assert_allclose(coords.ra.deg, [157.5, np.nan, 165.0])
        np.testing.assert_allclose(coords.dec.deg, [-5.5, np.nan, 6.0])

    def test_serialized_coordinates(self, tmp_path):
        """The columns astropy writes for a SkyCoord keep their names."""
        from astropy.coordinates import SkyCoord
        from astropy.table import QTable

        path = tmp_path / "table.fits"
        table = QTable({name: np.ones(2) for name in ("jm", "km", "e")})
        table["pos"] = SkyCoord([1.0, 2.0], [0.1, 0.2], unit="rad")
        table.write(path)
        phot = Photometry.from_fits(
            path, self.BANDS, self.LAW, lon="pos.ra", lat="pos.dec"
        )
        np.testing.assert_allclose(phot.coordinates.ra.rad, [1.0, 2.0])

    def test_missing_column(self, tmp_path):
        with pytest.raises(KeyError, match="nope"):
            self._read(tmp_path / "table.fits", [], lon="nope")


@pytest.mark.parametrize("cls", [Photometry, Colors])
def test_number_of_features(cls):
    """The patterns are bit masks, which collided beyond 64 features."""

    def build(n):
        names = [f"x{i}" for i in range(n)]
        values = {name: np.array([1.0, np.nan]) for name in names}
        values[names[0]] = values[names[-1]] = np.ones(2)
        return cls(
            values,
            dict.fromkeys(names, np.full(2, 0.1)),
            dict(zip(names, np.linspace(2, 1, n), strict=True)),
        )

    keys = [group.key for group in build(62).pattern_groups()]
    assert keys == [(0, 61), tuple(range(62))]
    with pytest.raises(ValueError, match="At most 62"):
        build(63)


class TestColors:
    def test_pattern_selection(self):
        col = Colors(
            colors={
                "J-H": np.array([0.5, np.nan]),
                "H-Ks": np.array([0.3, 0.2]),
            },
            errors={
                "J-H": np.array([0.05, 0.05]),
                "H-Ks": np.array([0.04, 0.04]),
            },
            reddening={"J-H": 0.95, "H-Ks": 0.55},
        )
        groups = {g.key: g for g in col.pattern_groups()}
        # Missing colors select dimensions instead of chaining
        assert np.allclose(groups[(1,)].projection, [[0.0, 1.0]])
        assert np.allclose(groups[(0, 1)].projection, np.eye(2))
        # Diagonal error covariance
        assert np.allclose(groups[(0, 1)].covariances[0], np.diag([0.05**2, 0.04**2]))

    def test_single_color_allowed(self):
        col = Colors(
            colors={"J-H": np.array([0.5, 0.6])},
            errors={"J-H": np.array([0.05, 0.05])},
            reddening={"J-H": 0.95},
        )
        assert col.n_colors == 1
        assert len(col.pattern_groups()) == 1

    def test_raw_colors_deprecated(self):
        col = Colors(
            colors={"J-H": np.array([0.5, 0.6])},
            errors={"J-H": np.array([np.nan, 0.05])},
            reddening={"J-H": 0.95},
        )
        assert np.isnan(col.colors[0, 0])
        with pytest.warns(DeprecationWarning, match="version 3.0"):
            assert np.allclose(col.raw_colors[:, 0], [0.5, 0.6])
