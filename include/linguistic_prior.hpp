#ifndef AGGLU_INFER_LINGUISTIC_PRIOR_HPP
#define AGGLU_INFER_LINGUISTIC_PRIOR_HPP
#include <algorithm>
#include <initializer_list>
#include <string>
#include <vector>

namespace LinguisticPrior {
inline size_t characters(const std::string& text) {
    size_t result = 0;
    for (unsigned char c : text) if ((c & 0xc0) != 0x80) ++result;
    return result;
}
inline bool containsAny(const std::string& text, std::initializer_list<const char*> choices) {
    for (const auto* choice : choices) if (text.find(choice) != std::string::npos) return true;
    return false;
}
inline bool endsAny(std::string text, std::initializer_list<const char*> choices) {
    while (!text.empty() && (text.back() == ' ' || text.back() == '\n' || text.back() == '\r')) text.pop_back();
    for (const auto* choice : choices) {
        const std::string suffix(choice);
        if (text.size() >= suffix.size() && text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0) {
            return true;
        }
    }
    return false;
}
inline int occurrences(const std::string& text, const std::string& part) {
    int count = 0;
    for (size_t p = 0; (p = text.find(part, p)) != std::string::npos; p += part.size()) ++count;
    return count;
}
inline bool addedAny(const std::string& previous, const std::string& source,
                     std::initializer_list<const char*> choices) {
    for (const auto* choice : choices) if (occurrences(source, choice) > occurrences(previous, choice)) return true;
    return false;
}
inline std::vector<double> features(const std::string& previous, const std::string& source) {
    const std::string delta = source.compare(0, previous.size(), previous) == 0 ? source.substr(previous.size()) : source;
    const bool predicate = endsAny(previous, {"です", "ます", "でした", "ました", "だった", "ない", "ません", "る", "た"});
    const bool newNegative = addedAny(previous, source, {"ない", "なかった", "ません", "なければ", "なく", "ぬ", "ずに"});
    const int quoteDepth = std::max(0, occurrences(previous, "「") + occurrences(previous, "『") -
                                      occurrences(previous, "」") - occurrences(previous, "』"));
    return {
        static_cast<double>(characters(source)), static_cast<double>(characters(delta)),
        static_cast<double>(characters(previous)),
        static_cast<double>(occurrences(delta, "。") + occurrences(delta, "、") + occurrences(delta, "？") +
                            occurrences(delta, ".") + occurrences(delta, ",") + occurrences(delta, "?")),
        endsAny(previous, {"が", "を", "に", "は", "も", "へ", "の", "には", "とは"}) ? 1.0 : 0.0,
        endsAny(previous, {"ので", "から", "けど", "けれど", "なら", "場合", "ても", "ながら", "たり", "て", "ば"}) ? 1.0 : 0.0,
        predicate ? 1.0 : 0.0,
        newNegative ? 1.0 : 0.0,
        addedAny(previous, source, {"場合", "なら", "たら", "れば", "とき", "時には"}) ? 1.0 : 0.0,
        addedAny(previous, source, {"しかし", "けれど", "ところが", "ただし", "一方", "でも", "けど"}) ? 1.0 : 0.0,
        predicate && addedAny(previous, source, {"こと", "もの", "人", "方", "理由", "場合", "ため", "わけ"}) ? 1.0 : 0.0,
        static_cast<double>(occurrences(delta, "」") + occurrences(delta, "』")),
        static_cast<double>(quoteDepth),
        endsAny(source, {"です", "ます", "でした", "ました", "だった", "ない", "ません", "る", "た"}) ? 1.0 : 0.0,
        containsAny(source, {"ない", "なかった", "ません", "なければ", "なく", "ぬ", "ずに"}) ? 1.0 : 0.0,
        addedAny(previous, source, {"という", "と思", "と考", "との", "そうだ"}) ? 1.0 : 0.0,
        containsAny(delta, {"は", "が", "を", "には", "とは"}) ? 1.0 : 0.0,
        endsAny(previous, {"か", "？", "?", "でしょう"}) ? 1.0 : 0.0
    };
}
}
#endif
