// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only
// The A2 model from nam-cpu-trainer (nam-train/NAM.h, commit 079de4d), without the static training part: only the
// forward pass (cpugrad derives the backward one). Weights in the order of .nam files.
#pragma once

#include <functional>
#include <tuple>
#include <utility>

#include "GraphCpu.h"
#include "GraphModel.h"

namespace pnam
{
using namespace cpugrad;

template <int Channels, int KernelSize, int Dilation, typename Backend>
struct A2Layer
{
    explicit A2Layer(ActivationType type) : activation(type) {}

    GraphModuleT<typename Backend::template Conv1D<Channels, Channels, KernelSize, true, Dilation>> conv;
    GraphModuleT<typename Backend::template Dense<1, Channels, false>> conditionMixIn;
    GraphModuleT<typename Backend::template Activation<Channels>> activation;
    GraphModuleT<typename Backend::template Dense<Channels, Channels, true>> oneByOne;
};

template <int Channels, typename KernelSizeSequence, typename DilationSequence, typename Backend>
class A2ModelT;

template <int Channels, int... KernelSizes, int... Dilations, typename Backend>
class A2ModelT<Channels, std::integer_sequence<int, KernelSizes...>, std::integer_sequence<int, Dilations...>, Backend> :
    public GraphModelT<Backend, 1, 1>
{
    using Layers = std::tuple<A2Layer<Channels, KernelSizes, Dilations, Backend>...>;

public:
    explicit A2ModelT(ActivationType activation = ActivationType::LeakyReLU) : layers(((void)KernelSizes, activation)...)
    {
        this->AddModules(rechannel);
        std::apply([&](auto&... layer) { (this->AddModules(layer.conv, layer.conditionMixIn, layer.oneByOne), ...); }, layers);
        this->AddModules(headConv);
    }

    // Not one of the trained weights (NAM's head_scale). Before the first Forward().
    void SetHeadScale(float scale) { headScale = scale; }

protected:
    ValueT<Backend, 1> Build(const ValueT<Backend, 1>& input) override
    {
        ValueT<Backend, Channels> x = rechannel(input);
        SumT<Backend, Channels> head;

        std::apply([&](auto&... layer)
            {
                auto step = [&](auto& l)
                    {
                        auto activationOut = l.activation(l.conv(x) + l.conditionMixIn(input));
                        head += activationOut;
                        x = x + l.oneByOne(activationOut);  // the last layer's one is not needed and is not computed
                    };
                (step(layer), ...);
            }, layers);

        // The head sum (and its gradient) stays at 32 bits even in 16-bit mode: every layer goes through it
        const ValueT<Backend, Channels> sum = head;
        sum.GetNode()->FullPrecision = true;

        return headConv(sum) * std::cref(headScale);
    }

private:
    GraphModuleT<typename Backend::template Dense<1, Channels, false>> rechannel;
    Layers layers;
    GraphModuleT<typename Backend::template AutoConv1D<Channels, 1, 16, true>> headConv;
    float headScale = 0.01f;
};

using A2KernelSizes = std::integer_sequence<int, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6>;
using A2Dilations = std::integer_sequence<int, 1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239>;

template <int Channels, typename Backend>
using A2 = A2ModelT<Channels, A2KernelSizes, A2Dilations, Backend>;
}
