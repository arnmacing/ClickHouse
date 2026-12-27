#include <gtest/gtest.h>

#include <Storages/MergeTree/VectorSimilarity/PdxStreams.h>

#include <Common/Exception.h>
#include <IO/ReadBuffer.h>
#include <IO/ReadBufferFromString.h>
#include <IO/WriteBufferFromString.h>

#include <algorithm>
#include <cstddef>
#include <istream>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

namespace DB::ErrorCodes
{
    extern const int CANNOT_READ_ALL_DATA;
}

namespace
{

using DB::Exception;
using DB::ReadBuffer;
using DB::ReadBufferFromString;
using DB::ReadBufferStreamBuf;
using DB::WriteBufferFromOwnString;
using DB::WriteBufferStreamBuf;

std::string makePayload(size_t size, char seed)
{
    std::string payload(size, '\0');
    unsigned char value = static_cast<unsigned char>(seed);
    for (char & byte : payload)
    {
        byte = static_cast<char>(value);
        value = static_cast<unsigned char>(value * 31 + 7);
    }
    return payload;
}

/// Serves `data` in chunks of `chunk_size` bytes, like a compressed stream whose blocks are decompressed one at a
/// time. Optionally throws from `nextImpl` once `chunks_before_throw` chunks have been served.
class ChunkedReadBuffer : public ReadBuffer
{
public:
    ChunkedReadBuffer(std::string data_, size_t chunk_size_, std::optional<size_t> chunks_before_throw_ = {})
        : ReadBuffer(nullptr, 0)
        , data(std::move(data_))
        , chunk_size(chunk_size_)
        , chunks_before_throw(chunks_before_throw_)
    {
    }

    size_t chunksServed() const { return chunks_served; }

private:
    bool nextImpl() override
    {
        if (chunks_before_throw && chunks_served >= *chunks_before_throw)
            throw Exception(DB::ErrorCodes::CANNOT_READ_ALL_DATA, "Simulated read failure");

        if (served >= data.size())
            return false;

        const size_t n = std::min(chunk_size, data.size() - served);
        chunk.assign(data.data() + served, n);
        served += n;
        ++chunks_served;
        /// `ReadBuffer::set` hides the three-argument `BufferBase::set` and would leave the working buffer empty.
        BufferBase::set(chunk.data(), n, 0);
        return true;
    }

    std::string data;
    size_t chunk_size;
    std::optional<size_t> chunks_before_throw;
    std::string chunk;
    size_t served = 0;
    size_t chunks_served = 0;
};

std::string writeThroughStream(const std::string & payload)
{
    WriteBufferFromOwnString out;
    {
        WriteBufferStreamBuf stream_buf(out);
        std::ostream stream(&stream_buf);

        /// `write` goes through `xsputn`, `put` through `overflow`.
        const size_t half = payload.size() / 2;
        stream.write(payload.data(), static_cast<std::streamsize>(half));
        for (size_t i = half; i < payload.size(); ++i)
            stream.put(payload[i]);
        stream.flush();
        EXPECT_TRUE(stream.good());
    }
    out.finalize();
    return out.str();
}

}


TEST(PdxStreams, WriteRoundTrip)
{
    const std::string payload = makePayload(100'001, 3);
    EXPECT_EQ(writeThroughStream(payload), payload);
    EXPECT_EQ(writeThroughStream(""), "");
}

TEST(PdxStreams, ReadByteByByte)
{
    const std::string payload = makePayload(1'000, 5);
    ChunkedReadBuffer in(payload, 7);
    ReadBufferStreamBuf stream_buf(in);
    std::istream stream(&stream_buf);

    std::string read;
    for (int c = stream.get(); c != std::istream::traits_type::eof(); c = stream.get())
        read.push_back(static_cast<char>(c));

    EXPECT_EQ(read, payload);
    EXPECT_TRUE(stream.eof());
    EXPECT_EQ(in.chunksServed(), (payload.size() + 6) / 7);

    stream_buf.commit();
    EXPECT_EQ(in.count(), payload.size());
    EXPECT_TRUE(in.eof());
}

TEST(PdxStreams, ReadLargeBlocksAcrossChunks)
{
    const std::string payload = makePayload(10'000, 11);
    ChunkedReadBuffer in(payload, 1'000);
    ReadBufferStreamBuf stream_buf(in);
    std::istream stream(&stream_buf);

    std::string read(payload.size(), '\0');
    stream.read(read.data(), 1'500);
    EXPECT_EQ(stream.gcount(), 1'500);
    stream.read(read.data() + 1'500, static_cast<std::streamsize>(payload.size() - 1'500));
    EXPECT_EQ(stream.gcount(), static_cast<std::streamsize>(payload.size() - 1'500));
    EXPECT_TRUE(stream.good());
    EXPECT_EQ(read, payload);

    /// Nothing is left: a further read hits EOF and fails.
    char extra = 0;
    stream.read(&extra, 1);
    EXPECT_EQ(stream.gcount(), 0);
    EXPECT_TRUE(stream.eof());
    EXPECT_TRUE(stream.fail());
}

TEST(PdxStreams, ReadSingleWindow)
{
    const std::string payload = makePayload(4'096, 13);
    ReadBufferFromString in(payload);
    ReadBufferStreamBuf stream_buf(in);
    std::istream stream(&stream_buf);

    std::string read(payload.size(), '\0');
    stream.read(read.data(), static_cast<std::streamsize>(payload.size()));
    EXPECT_EQ(stream.gcount(), static_cast<std::streamsize>(payload.size()));
    EXPECT_EQ(read, payload);

    stream_buf.commit();
    EXPECT_EQ(in.position(), in.buffer().end());
    EXPECT_TRUE(in.eof());
}

TEST(PdxStreams, TwoPayloadsBackToBack)
{
    const std::string first = makePayload(1'234, 17);
    const std::string second = makePayload(2'345, 19);

    /// The first payload ends in the middle of a chunk.
    ChunkedReadBuffer in(first + second, 500);
    {
        ReadBufferStreamBuf stream_buf(in);
        std::istream stream(&stream_buf);
        std::string read(first.size(), '\0');
        stream.read(read.data(), static_cast<std::streamsize>(first.size()));
        EXPECT_EQ(read, first);

        stream_buf.commit();
        EXPECT_EQ(in.count(), first.size());
        /// 1234 bytes live in chunks 1-3; the stream did not read ahead into chunk 4.
        EXPECT_EQ(in.chunksServed(), 3u);
    }

    /// The rest is read by a second stream over the same ReadBuffer, exactly from where the first one stopped.
    {
        ReadBufferStreamBuf stream_buf(in);
        std::istream stream(&stream_buf);
        std::string read(second.size(), '\0');
        stream.read(read.data(), static_cast<std::streamsize>(second.size()));
        EXPECT_EQ(stream.gcount(), static_cast<std::streamsize>(second.size()));
        EXPECT_EQ(read, second);
    }
    EXPECT_EQ(in.count(), first.size() + second.size());
    EXPECT_TRUE(in.eof());
}

TEST(PdxStreams, PrefixIsReturnedFirst)
{
    const std::string payload = makePayload(2'000, 41);
    ChunkedReadBuffer in(payload, 500);
    DB::VectorWithMemoryTracking<char> prefix(700);
    in.readStrict(prefix.data(), prefix.size());

    ReadBufferStreamBuf stream_buf(in, std::move(prefix));
    std::istream stream(&stream_buf);
    std::string read(1'500, '\0');
    stream.read(read.data(), 300);
    /// Nothing of the prefix is given back to the ReadBuffer.
    stream_buf.commit();
    EXPECT_EQ(in.count(), 700u);
    stream.read(read.data() + 300, 1'200);
    EXPECT_EQ(read, payload.substr(0, 1'500));
    stream_buf.commit();
    EXPECT_EQ(in.count(), 1'500u);
}

TEST(PdxStreams, PayloadEndsAtChunkBoundary)
{
    const std::string first = makePayload(1'000, 23);
    const std::string second = makePayload(300, 29);

    ChunkedReadBuffer in(first + second, 500);
    {
        ReadBufferStreamBuf stream_buf(in);
        std::istream stream(&stream_buf);
        std::string read(first.size(), '\0');
        stream.read(read.data(), static_cast<std::streamsize>(first.size()));
        EXPECT_EQ(read, first);
        /// The window is exhausted, but `next` was not called: no read-ahead past the consumed byte.
        EXPECT_EQ(in.chunksServed(), 2u);
    }
    /// The destructor committed; the ReadBuffer continues with the second payload.
    EXPECT_EQ(in.count(), first.size());
    std::string read(second.size(), '\0');
    in.readStrict(read.data(), second.size());
    EXPECT_EQ(read, second);
    EXPECT_TRUE(in.eof());
}

TEST(PdxStreams, EmptyInput)
{
    ChunkedReadBuffer in("", 16);
    ReadBufferStreamBuf stream_buf(in);
    std::istream stream(&stream_buf);
    EXPECT_EQ(stream.get(), std::istream::traits_type::eof());
    EXPECT_TRUE(stream.eof());
    stream_buf.commit();
    EXPECT_EQ(in.count(), 0u);
}

TEST(PdxStreams, ExceptionFromNextPropagatesWithBadbitMask)
{
    const std::string payload = makePayload(3'000, 31);
    ChunkedReadBuffer in(payload, 1'000, /*chunks_before_throw=*/2);
    ReadBufferStreamBuf stream_buf(in);
    std::istream stream(&stream_buf);
    stream.exceptions(std::ios::badbit);

    std::string read(payload.size(), '\0');
    stream.read(read.data(), 1'500);
    EXPECT_EQ(stream.gcount(), 1'500);

    bool thrown = false;
    try
    {
        /// Crosses into the third chunk, whose `nextImpl` throws.
        stream.read(read.data() + 1'500, 1'000);
    }
    catch (const Exception & e)
    {
        thrown = true;
        EXPECT_EQ(e.code(), DB::ErrorCodes::CANNOT_READ_ALL_DATA);
    }
    EXPECT_TRUE(thrown);
    EXPECT_TRUE(stream.bad());
    /// The destructor of `stream_buf` must not touch the cancelled ReadBuffer: the window was detached before `next`.
}

TEST(PdxStreams, ExceptionFromNextIsSwallowedWithoutMask)
{
    const std::string payload = makePayload(3'000, 37);
    ChunkedReadBuffer in(payload, 1'000, /*chunks_before_throw=*/1);
    ReadBufferStreamBuf stream_buf(in);
    std::istream stream(&stream_buf);

    std::string read(payload.size(), '\0');
    stream.read(read.data(), 1'500);
    EXPECT_TRUE(stream.bad());
    EXPECT_FALSE(stream.good());
}
