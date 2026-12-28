// tests/core/conversation_store_reserve_cases.cpp - conversation_store_test cases for the reserve container
// wired for real: put, load (whole, and the K/V left in place), eviction giving a region back and a later write
// reusing it, restart, plain files beside it (none migrated or removed), and the failures - a container whose
// payload cannot hold an image refuses the write instead of falling back to plain files, a second holder fails
// its open, and the images live only under the directory the store was opened with. Small sizes throughout.
#include "conversation_store_fixture.hpp"
#include "../../src/core/conversation_reserve.hpp"
#include "../../src/core/conversation_store_format.hpp"

using namespace basalt::core;

namespace conversation_store_test {
namespace {

constexpr uint64_t kContainer = 4ull << 20;   // a small container: the sizes the tests are run at

// a small running state: 64 KiB of main state, the rest as the big fixture's shape has them
ConversationCheckpoint small_state(const std::vector<int32_t>& ids, size_t len) {
    ConversationCheckpoint c;
    c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
    fill(c.state_a, 64u << 10);
    fill(c.state_b, 1024);
    fill(c.state_c, 12 * 3 * 512);
    fill(c.state_d, 12 * 512);
    fill(c.state_e, 12 * 4);
    return c;
}

// a small conversation: 300 tokens, the checkpoint at the live end holding the live state itself (its state
// file, as the write lays it out), small K/V without an indexer
SavedConversation small_image(const std::vector<int32_t>& ids) {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = (int64_t) i + 1;
    s.layer_lo = 0;
    s.layer_hi = 4;
    ConversationCheckpoint at = small_state(ids, ids.size());
    s.live = at;
    s.checkpoints.push_back(std::move(at));
    s.kv.push_back(kv_layer((int64_t) ids.size(), false));
    return s;
}

std::vector<int32_t> ids_of(int seed, size_t n = 300) {
    std::vector<int32_t> ids(n);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 11 + seed);
    return ids;
}

// a store with a fresh container of its own, opened on `dir`
bool open_reserved(ConversationStore& st, const std::string& dir, uint64_t id, uint64_t budget, std::string& err) {
    auto r = std::make_unique<ConversationReserve>();
    if (!r->open(dir, kContainer, err)) return false;
    st.adopt_reserve(std::move(r));
    return st.open(dir, id, budget, err);
}

// the container file's path, and whether only it sits under `dir`'s shared folder
bool container_present(const std::string& dir) {
    uint64_t bytes = 0;
    return basalt::platform::file_size(dir + "/.shared/" + (kReserveContainerName + sizeof(".shared/") - 1), bytes) &&
           bytes > 0;
}
}  // namespace

// put, load whole, load with the K/V left in the container, and no plain file beside them
void reserve_write_load(const std::string& dir, uint64_t id) {
    std::string err;
    const std::vector<int32_t> ids = ids_of(3);
    const SavedConversation img = small_image(ids);
    {
        Store st;
        CHECK(open_reserved(st, dir, id, 1ull << 20, err));
        const auto s0 = st.stats();
        CHECK(s0.reserve_on && s0.reserve_bytes == kContainer && s0.reserve_used == 0);
        CHECK(st.put(SavedConversation(img), 1ull << 20));
        st.flush();
        CHECK(st.holds(ids, {}, 0));
        const auto s1 = st.stats();
        CHECK(s1.files == 1 && s1.reserve_on && s1.reserve_used > 0 && s1.reserve_used < s1.reserve_bytes);
        CHECK(files_of(dir, 0).empty());   // the image lives in the container, not beside it
        CHECK(container_present(dir));
        const auto m = st.best(prompt_at(ids, ids.size()).data(), ids.size() + 1, {}, 0);
        CHECK(m.tokens == (int64_t) ids.size());
        SavedConversation got;
        CHECK(st.load(m, got, err) && same_kv(got.kv, img.kv) && same_state(got.live, img.live));
        check_kv_read(st, m);   // the K/V read stays in its container ranges, hash-checked
        CHECK(st.stats().files == 1 && files_of(dir, 0).empty());
    }
    {   // a store without a container on the same directory sees nothing of it
        Store plain;
        CHECK(plain.open(dir, id, 1ull << 20, err));
        CHECK(!plain.holds(ids, {}, 0));   // the container's images are the holder's, not the directory's
        CHECK(plain.enabled());
    }
    remove_dir(dir);
}

// eviction gives the region back and the next write takes the same place again
void reserve_evict_reuse(const std::string& dir, uint64_t id) {
    std::string err;
    const std::vector<int32_t> a = ids_of(5), b = ids_of(9);
    const SavedConversation img_b = small_image(b);
    Store st;
    CHECK(open_reserved(st, dir, id, 1ull << 19, err));   // the budget holds one conversation
    CHECK(st.put(SavedConversation(small_image(a)), 1ull << 19));
    st.flush();
    uint64_t region_a = 0;
    {
        ConversationStoreFixture::mutex(st).lock();
        CHECK(ConversationStoreFixture::entries(st).size() == 1 && ConversationStoreFixture::entries(st)[0]->reserve);
        region_a = ConversationStoreFixture::entries(st)[0]->region_off;
        CHECK(region_a > 0);
        ConversationStoreFixture::mutex(st).unlock();
    }
    CHECK(st.put(SavedConversation(img_b), 1ull << 19));
    st.flush();
    CHECK(st.stats().evicted >= 1 && !st.holds(a, {}, 0) && st.holds(b, {}, 0));
    {
        ConversationStoreFixture::mutex(st).lock();
        CHECK(ConversationStoreFixture::entries(st).size() == 1 && ConversationStoreFixture::entries(st)[0]->reserve);
        CHECK(ConversationStoreFixture::entries(st)[0]->region_off == region_a);   // the freed range is handed out first
        ConversationStoreFixture::mutex(st).unlock();
    }
    const auto m = st.best(prompt_at(b, b.size()).data(), b.size() + 1, {}, 0);
    SavedConversation got;
    CHECK(st.load(m, got, err) && same_kv(got.kv, img_b.kv));
    CHECK(files_of(dir, 0).empty());
    remove_dir(dir);
}

// a restart: the container's records come back, the images read again, still no plain files
void reserve_restart(const std::string& dir, uint64_t id) {
    std::string err;
    const std::vector<int32_t> ids = ids_of(7);
    const SavedConversation img = small_image(ids);
    {
        Store st;
        CHECK(open_reserved(st, dir, id, 1ull << 20, err));
        CHECK(st.put(SavedConversation(img), 1ull << 20));
        st.flush();
    }
    {
        Store st;
        CHECK(open_reserved(st, dir, id, 1ull << 20, err));
        CHECK(st.put(SavedConversation(img), 1ull << 20));
        st.flush();
    }
    {
        Store st;
        CHECK(open_reserved(st, dir, id, 1ull << 20, err));   // the holder lock is free after the close
        CHECK(st.holds(ids, {}, 0));
        const auto m = st.best(prompt_at(ids, ids.size()).data(), ids.size() + 1, {}, 0);
        SavedConversation got;
        CHECK(st.load(m, got, err) && same_kv(got.kv, img.kv) && same_state(got.live, img.live));
        CHECK(files_of(dir, 0).empty());   // nothing was migrated out, and none was written beside it
        check_kv_read(st, m);
    }
    remove_dir(dir);
}

// plain files the store had before the container stand beside it: read, never migrated, never removed
void reserve_coexist_plain(const std::string& dir, uint64_t id) {
    std::string err;
    const std::vector<int32_t> old_ids = ids_of(13), new_ids = ids_of(17);
    const SavedConversation old_img = small_image(old_ids), new_img = small_image(new_ids);
    {
        Store plain;
        CHECK(plain.open(dir, id, 1ull << 20, err));   // before the container: the old layout
        CHECK(plain.put(SavedConversation(old_img), 1ull << 20));
        plain.flush();
    }
    const auto before = dir_files(dir);
    {
        Store st;
        CHECK(open_reserved(st, dir, id, 1ull << 20, err));
        CHECK(st.holds(old_ids, {}, 0));   // the plain snapshot is still indexed
        CHECK(st.put(SavedConversation(new_img), 1ull << 20));   // the new one lands in the container
        st.flush();
        const auto m_old = st.best(prompt_at(old_ids, old_ids.size()).data(), old_ids.size() + 1, {}, 0);
        const auto m_new = st.best(prompt_at(new_ids, new_ids.size()).data(), new_ids.size() + 1, {}, 0);
        CHECK(m_old.tokens == (int64_t) old_ids.size() && m_new.tokens == (int64_t) new_ids.size());
        SavedConversation got;
        CHECK(st.load(m_old, got, err) && same_kv(got.kv, old_img.kv));
        CHECK(st.load(m_new, got, err) && same_kv(got.kv, new_img.kv));
        {
            ConversationStoreFixture::mutex(st).lock();
            bool saw_plain = false, saw_reserve = false;
            for (const auto& e : ConversationStoreFixture::entries(st))
                if (e->mine) (e->reserve ? saw_reserve : saw_plain) = true;
            ConversationStoreFixture::mutex(st).unlock();
            CHECK(saw_plain && saw_reserve);   // both kinds live side by side
        }
    }
    const auto after = dir_files(dir);
    CHECK(before.size() == after.size());   // the old place is untouched
    // the plain snapshot the container found there is untouched: the same names and bytes as before
    size_t same = 0;
    for (const auto& [name, bytes] : before) {
        auto it = after.find(name);
        if (it != after.end() && it->second == bytes) ++same;
    }
    CHECK(same == before.size() && before.size() > 0);   // every earlier file is still there, byte for byte
    remove_dir(dir);
}

// a container whose payload cannot hold an image refuses the write: no plain fallback, the store says so
void reserve_no_silent_fallback(const std::string& dir, uint64_t id) {
    std::string err;
    const std::vector<int32_t> a = ids_of(21), b = ids_of(25);
    {
        auto r = std::make_unique<ConversationReserve>();
        CHECK(r->open(dir, 512ull << 10, err));   // a small container under a huge budget
        Store st;
        st.adopt_reserve(std::move(r));
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(small_image(a)), 1ull << 30));
        st.flush();
        CHECK(st.holds(a, {}, 0));
        const bool put_b = st.put(SavedConversation(small_image(b)), 1ull << 30);
        st.flush();
        CHECK(st.stats().dropped >= 1 && !st.holds(b, {}, 0));   // the payload is full: the write fails, though the budget would hold it
        CHECK(!st.holds(b, {}, 0));
        CHECK(st.holds(a, {}, 0));   // what landed stays readable
        CHECK(files_of(dir, 0).empty());   // nothing fell back to plain files
        CHECK(st.stats().reserve_on);   // and the reserve is still the one true thing: no downgrade said
    }
    remove_dir(dir);
    // a container another process holds: the store handed one fails its open outright
    {
        CHECK(basalt::platform::make_dirs(dir + "/.shared"));
        basalt::platform::FileLock holder;
        CHECK(basalt::platform::try_lock_file(dir + "/.shared/reserve-holder", holder));
        auto r = std::make_unique<ConversationReserve>();
        std::string why;
        CHECK(!r->open(dir, kContainer, why));   // the container itself refuses
        Store st;
        st.adopt_reserve(std::move(r));
        CHECK(!st.open(dir, id, 1ull << 20, err));   // and the store handed it fails: no quiet plain files
        CHECK(!st.enabled());
        CHECK(!st.stats().reserve_on);
        basalt::platform::unlock_file(holder);   // the hand takes its lock back
    }
    {   // the holder gone, the same directory opens with its container again
        Store st;
        CHECK(open_reserved(st, dir, id, 1ull << 20, err));
        CHECK(st.stats().reserve_on);
    }
    remove_dir(dir);
}

// two holders, and a plain store beside them: the first holds the container, the second fails its open,
// a store that asked for none works on plain files as always
void reserve_two_holders(const std::string& dir, uint64_t id) {
    std::string err;
    const std::vector<int32_t> ids = ids_of(31);
    Store a;
    CHECK(open_reserved(a, dir, id, 1ull << 20, err));
    CHECK(a.put(SavedConversation(small_image(ids)), 1ull << 20));
    a.flush();
    {
        Store b;
        auto r = std::make_unique<ConversationReserve>();
        std::string why;
        CHECK(!r->open(dir, kContainer, why));   // the second holder fails at the container
        b.adopt_reserve(std::move(r));
        CHECK(!b.open(dir, id, 1ull << 20, err));   // and, handed it, fails its open
        CHECK(!b.enabled());
    }
    {
        Store plain;
        CHECK(plain.open(dir, id, 1ull << 20, err));   // no container asked for: plain files, as always
        CHECK(plain.enabled());
        CHECK(!plain.holds(ids, {}, 0));   // the container's images are not its to read
    }
    const auto m = a.best(prompt_at(ids, ids.size()).data(), ids.size() + 1, {}, 0);
    SavedConversation got;
    CHECK(a.load(m, got, err));
    remove_dir(dir);
}

// two small directories, two stores: each container sits under its own directory, nothing crosses
void reserve_two_dirs(const std::string& dir_a, const std::string& dir_b, uint64_t id) {
    std::string err;
    const std::vector<int32_t> ids_a = ids_of(37), ids_b = ids_of(41);
    Store a, b;
    CHECK(open_reserved(a, dir_a, id, 1ull << 20, err));
    CHECK(open_reserved(b, dir_b, id, 1ull << 20, err));
    CHECK(a.put(SavedConversation(small_image(ids_a)), 1ull << 20));
    CHECK(b.put(SavedConversation(small_image(ids_b)), 1ull << 20));
    a.flush();
    b.flush();
    CHECK(a.holds(ids_a, {}, 0) && !a.holds(ids_b, {}, 0));
    CHECK(b.holds(ids_b, {}, 0) && !b.holds(ids_a, {}, 0));
    const auto sa = a.stats(), sb = b.stats();
    CHECK(sa.reserve_on && sb.reserve_on && sa.reserve_used > 0 && sb.reserve_used > 0);
    CHECK(container_present(dir_a) && container_present(dir_b));
    // each store was opened with its own directory: no container anywhere else
    const auto m = b.best(prompt_at(ids_a, ids_a.size()).data(), ids_a.size() + 1, {}, 0);
    CHECK(m.tokens == 0);   // a's image is not b's to read
    remove_dir(dir_a);
    remove_dir(dir_b);
}

// the effective directory wins: the container is created there, and a stale snapshot somewhere else is left
// alone and never used
void reserve_dir_override(const std::string& dir_effective, const std::string& dir_old, uint64_t id) {
    std::string err;
    const std::vector<int32_t> old_ids = ids_of(43), new_ids = ids_of(47);
    {   // a snapshot at the old place
        Store old_st;
        CHECK(old_st.open(dir_old, id, 1ull << 20, err));
        CHECK(old_st.put(SavedConversation(small_image(old_ids)), 1ull << 20));
        old_st.flush();
    }
    const auto before = dir_files(dir_old);
    {
        Store st;
        CHECK(open_reserved(st, dir_effective, id, 1ull << 20, err));   // the configured directory
        CHECK(container_present(dir_effective));   // the container is there, on that directory's volume
        CHECK(st.put(SavedConversation(small_image(new_ids)), 1ull << 20));
        st.flush();
        CHECK(st.holds(new_ids, {}, 0));
        CHECK(!st.holds(old_ids, {}, 0));   // the old place's snapshot is not this store's to read
        CHECK(st.best(prompt_at(old_ids, old_ids.size()).data(), old_ids.size() + 1, {}, 0).tokens == 0);
    }
    const auto after = dir_files(dir_old);
    CHECK(before.size() == after.size());   // the old place is untouched
    for (const auto& [name, bytes] : before) {
        auto it = after.find(name);
        CHECK(it != after.end() && it->second == bytes);
    }
    uint64_t old_reserved = 0;
    CHECK(!basalt::platform::file_size(dir_old + "/.shared/" +
                                       (kReserveContainerName + sizeof(".shared/") - 1), old_reserved));
    remove_dir(dir_effective);
    remove_dir(dir_old);
}

// a K/V read left in the container pins its region: an eviction during the read does not reuse it, and the
// region is given back once the read closes
void reserve_read_pin(const std::string& dir, uint64_t id) {
    std::string err;
    const std::vector<int32_t> ids = ids_of(53);
    Store st;
    CHECK(open_reserved(st, dir, id, 1ull << 20, err));
    CHECK(st.put(SavedConversation(small_image(ids)), 1ull << 20));
    st.flush();
    const auto m = st.best(prompt_at(ids, ids.size()).data(), ids.size() + 1, {}, 0);
    CHECK(m.tokens > 0);
    std::unique_ptr<ConversationKvRead> kv;
    SavedConversation part;
    CHECK(st.load(m, part, err, &kv) && kv != nullptr);
    uint64_t used_in_read = st.stats().reserve_used;
    st.clear();   // everything drops while the read is open
    CHECK(st.stats().reserve_used == used_in_read);   // the pinned region stands, not reused
    std::vector<ConversationKv> got;
    CHECK(read_kv(*kv, part.kv, got, err));   // the read completes on bytes nothing overwrote
    kv.reset();
    std::string why;
    st.flush();
    st.clear();
    CHECK(st.stats().reserve_used == 0);   // and once the read closed, the region went back
    remove_dir(dir);
}
}  // namespace conversation_store_test
