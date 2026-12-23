// What gives phonemes to the speech models. The Phonemis data here is made up; real data is not needed.
#include "fake_backend.h"
#include "nlohmann/json.hpp"
#include "transformers/phonemizer.h"

#include <thread>
#include <vector>

using namespace transformers;

namespace {

void test_pinyin() {
#ifdef PINYIN_DICTIONARY
    if (!std::filesystem::exists(PINYIN_DICTIONARY)) { // on a device
        std::printf("no dictionary for pinyin\n");
        return;
    }
    const auto say = pinyin(PINYIN_DICTIONARY);
    CHECK(say("你好") == "ni2 hao3" && say("不是一個") == "bu2 shi4 yi2 ge4");
    CHECK(say("銀行行長在重慶長大") == "yin2 hang2 hang2 zhang3 zai4 chong2 qing4 zhang3 da4" && say("银行行长在重庆长大") == say("銀行行長在重慶長大"));
    CHECK(say("女兒說綠色的") == "nv3 er2 shuo1 lv4 se4 de5");
    CHECK(say("Hi 你好, 3天abc!") == "Hi ni2 hao3, 3 tian1 abc!");
    CHECK(say("") == "" && say("abc") == "abc" && say("\xf0\xa0\xae\xb7x") == "\xf0\xa0\xae\xb7x" && say("〇一") == "ling2 yi1");
    say("\xff\xe4"); // invalid UTF-8

    PinyinOptions options;
    options.sandhi = false;
    CHECK(pinyin(std::string(PINYIN_DICTIONARY) + "/", options)("你好") == "ni3 hao3");
    options.tones = PinyinOptions::Tones::marks;
    CHECK(pinyin(PINYIN_DICTIONARY, options)("你好，綠色的") == "nǐ hǎo，lǜ sè de");

    std::vector<std::thread> threads;
    std::vector<std::string> results(8);
    for (auto & r : results) threads.emplace_back([&say, &r] { for (int i = 0; i < 100; ++i) r = say("重新長大了"); });
    for (auto & t : threads) t.join();
    for (const auto & r : results) CHECK(r == "chong2 xin1 zhang3 da4 le5");

    TempDir tmp;
    CHECK_ERROR(pinyin(tmp.path), "'mandarin'");
    CHECK_ERROR(pinyin(tmp.path / "mandarin"), "cannot read the dictionary");
#else
    CHECK_ERROR(pinyin("mandarin"), "TFCPP_PINYIN");
#endif
}

void test_chinese_and_words() {
    const auto say = chinese_and_words([](const std::string &) { return "chinese"; }, [](const std::string &) { return "words"; });
    CHECK(say("你好") == "chinese" && say("〇") == "chinese" && say("Hello") == "words" && say("かな") == "words");
}

void test_phonemis() {
#ifdef TFCPP_PHONEMIS
    TempDir tmp;
    CHECK_ERROR(phonemis("en-us", tmp.path), "no lexicon and no model");
    const nlohmann::json words{ { "hello", "həlˈO" }, { "five", "fˈIv" }, { "dollars", "dˈɑləɹz" }, { "charge", "ʧˈɑɹʤ" } };
    write(tmp.path / "lexicon_full.json", words.dump());
    write(tmp.path / "lexicon_small.json", nlohmann::json{ { "hello", "hˈO" } }.dump());
    const auto say = phonemis("en-us", tmp.path);
    CHECK(say("Hello, charge $5!") == "həlˈO, ʧˈɑɹʤ fˈIv dˈɑləɹz!");
    PhonemisOptions options;
    options.ipa = true;
    CHECK(phonemis("en-us", tmp.path, options)("Hello, charge $5!") == "həlˈoʊ, tʃˈɑɹdʒ fˈaɪv dˈɑləɹz!");
    options.small_lexicon = true;
    CHECK(phonemis("en-us", tmp.path, options)("Hello") == "hˈoʊ");
    options.tagger = true;
    CHECK_ERROR(phonemis("en-us", tmp.path, options), "tagger.json");
    CHECK_ERROR(phonemis("xx", tmp.path), "'xx'");
    write(tmp.path / "lexicon.json", "{");
    CHECK_ERROR(phonemis("fr", tmp.path), "cannot be used for 'fr'");
    CHECK_ERROR(phonemis("zh", tmp.path), "segmenter.json");
#else
    CHECK_ERROR(phonemis("en-us", "en-us"), "TFCPP_PHONEMIS");
#endif
}

} // namespace

int main() {
    test_pinyin();
    test_chinese_and_words();
    test_phonemis();
    std::printf("ok\n");
}
