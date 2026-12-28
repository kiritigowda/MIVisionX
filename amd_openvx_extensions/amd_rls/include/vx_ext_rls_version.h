/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#ifndef VX_EXT_RLS_VERSION_H
#define VX_EXT_RLS_VERSION_H

/*!
 * \file
 * \brief vx_rls version
 * \defgroup group_vx_rls_version
 * \brief vx_rls version
 */

#include "vx_ext_rls.h"

#define VX_EXT_RLS_VERSION_MAJOR 1
#define VX_EXT_RLS_VERSION_MINOR 0
#define VX_EXT_RLS_VERSION_PATCH 0

#define VX_EXT_RLS_CHECK_VERSION(major, minor, patch)                                                  \
    ((VX_EXT_RLS_VERSION_MAJOR > (major)) ||                                                           \
     (VX_EXT_RLS_VERSION_MAJOR == (major) && VX_EXT_RLS_VERSION_MINOR > (minor)) ||                    \
     (VX_EXT_RLS_VERSION_MAJOR == (major) && VX_EXT_RLS_VERSION_MINOR == (minor) &&                    \
      VX_EXT_RLS_VERSION_PATCH >= (patch)))

#endif  // VX_EXT_RLS_VERSION_H
