#pragma once

#include "extensa/core/win_net.hpp"
#include "extensa/core/assert.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace extensa::tests {

class LoopbackHttpClient {
public:
    explicit LoopbackHttpClient(uint16_t port, uint32_t timeout_ms = 10000) {
        EXTENSA_ASSERT(compat::ensure_sockets_initialized());
        fd_ = static_cast<compat::socket_t>(::socket(AF_INET, SOCK_STREAM, 0));
        EXTENSA_ASSERT(fd_ != compat::kInvalidSocket);
        compat::set_socket_timeout_ms(fd_, SO_RCVTIMEO, timeout_ms);
        compat::set_socket_timeout_ms(fd_, SO_SNDTIMEO, timeout_ms);

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        EXTENSA_ASSERT(::connect(fd_, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);
    }

    ~LoopbackHttpClient() { compat::close_socket(fd_); }

    LoopbackHttpClient(const LoopbackHttpClient&) = delete;
    LoopbackHttpClient& operator=(const LoopbackHttpClient&) = delete;

    void send(std::string_view request) const {
        while (!request.empty()) {
            const auto sent = compat::socket_send(fd_, request.data(), request.size());
            if (sent < 0 && compat::socket_err_is_eintr(compat::socket_last_error())) continue;
            EXTENSA_ASSERT(sent > 0);
            request.remove_prefix(static_cast<size_t>(sent));
        }
    }

    compat::ssize_t read_some(char* buffer, size_t capacity) const {
        for (;;) {
            const auto received = compat::socket_recv(fd_, buffer, capacity);
            if (received >= 0 || !compat::socket_err_is_eintr(compat::socket_last_error())) {
                return received;
            }
        }
    }

    // Receive a response from a request that asks the server to close the connection.
    std::string read_to_eof() const {
        std::string response;
        char chunk[4096];
        for (;;) {
            const auto received = read_some(chunk, sizeof(chunk));
            EXTENSA_ASSERT(received >= 0);
            if (received == 0) return response;
            response.append(chunk, static_cast<size_t>(received));
        }
    }

private:
    compat::socket_t fd_ = compat::kInvalidSocket;
};

inline std::string send_loopback_http(uint16_t port, std::string_view request) {
    LoopbackHttpClient client(port);
    client.send(request);
    return client.read_to_eof();
}

inline std::string_view http_headers_of(std::string_view response) {
    return response.substr(0, response.find("\r\n\r\n"));
}

inline std::string_view http_body_of(std::string_view response) {
    const auto separator = response.find("\r\n\r\n");
    return separator == std::string_view::npos ? std::string_view{} : response.substr(separator + 4);
}

}  // namespace extensa::tests
