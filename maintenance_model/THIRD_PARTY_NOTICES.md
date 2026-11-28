# Third-party software and data

## Map sources

The paper's supply maps use the grid renderer in this repository and the local resource classifications in `visualisation/topology_resources.py`. Regional shapes, grid inputs and energy-system data retain their respective attribution and distribution terms.

The predecessor project credited Open-TYNDP and PyPSA-Eur for its bidding-zone geometry routines. The original notice is preserved below. [Upstream script](https://github.com/open-energy-transition/open-tyndp/blob/40183a40a706971fbfc7f391b2960c523e351218/scripts/build_bidding_zones.py) · [Upstream MIT licence](https://github.com/open-energy-transition/open-tyndp/blob/40183a40a706971fbfc7f391b2960c523e351218/LICENSES/MIT.txt)

```text
MIT License

Copyright 2017-2024 The PyPSA-Eur Authors

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Numerical methods and libraries

The solver uses Gurobi and the scientific Python stack. The GTEP input interface uses a separately supplied `fc-ruc-dcopf` checkout. The paper figures use Fabio Crameri's Scientific colour maps through `cmcrameri`. The references for the optimisation methods and data sources appear in the [method notes](docs/methods.md) and [bibliography](references.bib). [Scientific colour maps](https://www.fabiocrameri.ch/colourmaps/)
