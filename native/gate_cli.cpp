// SPDX-License-Identifier: Apache-2.0
#include "RetranslationGate.hpp"
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) {std::cerr << "Usage: aggluinfer_gate POLICIES < requests.jsonl\n"; return 2;}
    using json = nlohmann::json;
    json policies; std::ifstream file(argv[1]); file >> policies;
    translate_stream::RetranslationGate gate(policies);
    for (std::string line; std::getline(std::cin, line);) {
        if (line.empty()) continue;
        auto request = json::parse(line);
        auto decision = gate.decide(request);
        // This program simulates a successful translation; it does not run a model.
        if (decision.generate) gate.accept(request, {1}, {}, "");
        std::cout << json{{"id", request.at("id")}, {"generate", decision.generate},
            {"reason", decision.reason}, {"simulation_only", true}}.dump() << '\n';
    }
}
