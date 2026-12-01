# Convert a Shapefile to GMT format
# Requires the GDAL ogr2ogr executable to be available on PATH.

from argparse import ArgumentParser
import shutil
import gdaltools

class ShapefileConverter(object):
    def __init__(self, inputfile, epsg="EPSG:4326"):
        self.input = inputfile
        self.epsg = epsg
    
    def convertToGMT(self, outputfile, output_epsg=None):
        print(f"Converting from {self.input} to {outputfile}")
        ogr2ogr_path = shutil.which("ogr2ogr")
        if ogr2ogr_path is None:
            raise FileNotFoundError("ogr2ogr executable not found on PATH")
        ogr = gdaltools.Ogr2ogr(command_path=ogr2ogr_path)
        ogr.set_encoding("UTF-8")
        ogr.set_input(self.input, srs=self.epsg)
        ogr.set_output(outputfile, file_type='OGR_GMT', srs=output_epsg)
        ogr.execute()


if __name__ == "__main__":
    parser = ArgumentParser(description="Convert geometries from ESRI Shapefile format to GMT format")
    parser.add_argument("input",
                        help="ESRI Shapefile (*.shp)")
    parser.add_argument("output",
                        help="GMT file (*.gmt)")
    args = parser.parse_args()
    sc = ShapefileConverter(args.input)
    sc.convertToGMT(args.output)
